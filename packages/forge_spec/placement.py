"""The placement solver: stated relations to positions in the frame.

It solves only what the spec states. V1's solver also turned boxes over,
guessed which way was up from parameter names, and read V1's own requirement
record; this one does none of that (plan, section 2, cause N). Where the spec
leaves a position open (no position along an axis, no start angle for a bolt
circle), the solver centres it or starts it at 0 degrees and records an
**assumption**, which the person sees first when confirming.

Every body is axis-aligned in this version: the first sits on the origin, and
every other body or feature stands on, or cuts into, a face of something
placed before it. Faces have exactly the names the schema declares for the
kind (:data:`forge_spec.schema.KINDS`). A declared face the solver can't
offer (the face a standing item is joined by, a face a shell leaves open) is
*closed* with the reason, so the writer is told why.

Every field the spec gives is used, or it is a fault: an angle on a flat
face, a pattern value along an axis the face doesn't have, a position along
an axis a pattern already fixes. A value the solver silently dropped would
reach the person as if it had been applied.

Problems are routed by what they rest on (:func:`route`): an impossibility
that follows from the brief's own numbers is the person's (a question, or a
CAN'T); one that rests on a value the spec writer assumed is the writer's to
fix (a fault), so a draft can't end a run as CAN'T on an assumption of its
own. Only the values that bind are blamed: a hole too wide for a plate rests
on the hole's size and the plate's width, not its thickness; one too deep
rests on its depth and the plate's thickness, not its width.

Positions are in millimetres in the frame; directions are unit vectors. The
geometry (faces, outlines, exact fits, overlaps, material) is in
:mod:`forge_spec.geometry`.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial

from forge_numeric import scalar as fs
from forge_units import Q

from .draft import (
    PATTERN_ANGLES,
    At,
    AxisPosition,
    Choice,
    Counterbore,
    Countersink,
    EdgeRule,
    EdgeSet,
    Faces,
    Item,
    On,
    Orientation,
    PartSpec,
    Pattern,
    Place,
    Start,
    Symmetric,
    Through,
    axis_names,
)
from .edge_names import by_faces, faces_of
from .ends import Blind, ThroughAll, ThroughEverything, ThroughNext, UpToFace, end_of
from .frames import Frame, Rigid
from .geometry import (
    _REFERENCE,
    EPS,
    Across,
    BallFace,
    ConeFace,
    FlatFace,
    Footprint,
    Over,
    Part,
    SideFace,
    Slant,
    Source,
    Taper,
    Turned,
    Vec,
    _across_run,
    _parts_overlap,
    _point_in_parts,
    across_astride,
    across_down_the_tab,
    add_material,
    bbox,
    centred,
    cone_sag,
    copies_overlap,
    disc,
    face_footprint,
    first_close_pair,
    outline_within,
    reach,
    reaches_slant,
    shape_holds,
    shape_reach,
    shapes_overlap,
    side_material,
    side_most_material,
)
from .geometry import Turned as TurnedDepth
from .items.solve import SOLVE
from .items.solve._common import (
    _INDEX,
    _RESTS_ON_AN_ASSUMPTION,
    Face,
    Hollowing,
    _choice_of,
    _dir,
    _direction_of,
    _flatten,
    _is_through,
    _item_values,
    _opposite,
    _place_of,
    _size,
    _turn,
    bore_meets,
    degrees,
    mm,
    route,
    taper_meets,
)
from .items.solve.pattern import PATTERN_SOLVE
from .lean import MOST, Lean, along_in, ellipse, lean_of, leaning, through_in
from .outline import (
    Line,
    Piece,
    Shape,
    boundary_within,
    corner_against,
    grazes,
    pieces_apart,
)
from .problems import pointer
from .schema import DIRECTIONS, FACE_AXES, FACE_OWN_AXES, KINDS
from .values import Count, Provenance, Value

__all__ = [
    "MAX_COPIES",
    "Assumption",
    "FlatFace",
    "Instance",
    "Issue",
    "Layout",
    "SideFace",
    "as_placed",
    "curved_named",
    "edges_of",
    "footing_values",
    "height_of",
    "mm",
    "placed_spec",
    "route",
    "solve",
    "turned_outline",
]

#: The most copies of one item Forge places (a perforated sheet is a later stage).
MAX_COPIES = 10_000


@dataclass(frozen=True)
class Issue:
    """Something the solver couldn't settle.

    ``kind`` routes it: ``fault`` back to the spec writer (the draft is
    inconsistent), ``question`` to the person (the brief leaves it open or
    asks for something odd), ``cant`` to a CAN'T ending (it can't be made),
    ``unable`` to an UNABLE ending (Forge can't do it yet).
    """

    kind: str
    at: str
    message: str


@dataclass(frozen=True)
class Assumption:
    at: str
    message: str


@dataclass(frozen=True)
class Instance:
    """One copy of one item, placed."""

    item: str
    index: int
    origin: Vec  # bodies: centre of the base; features: centre on the host face
    normal: (
        Vec  # bodies and standing features: the way they grow; cuts: out of the face
    )
    host: tuple[str, int, str] | None  # (item, instance, face)
    #: The axes its length and width run along: the face's, or round a side (around, along).
    face_axes: tuple[str, str] | None = None
    #: Bodies and standing features: the box round them from where they stand
    #: (round a rod, from their point: the foot that follows the curve below it
    #: is not in it, so the box's size out of the side is the item's height).
    lo: Vec | None = None
    hi: Vec | None = None
    #: Leaning on its flat face (tilt; 1b's second move): its direction, the face's normal turned towards its lean.
    direction: Vec | None = None
    #: On a face of a turned or leaning item (1b's third move, step 2): the motion that takes it, as it is placed on
    #: that face upright (``local``), onto the part. Every program places, builds and judges it upright, then moves it.
    frame: Rigid | None = None
    local: Instance | None = None
    #: A cut through everything or up to a face (item 2b's first step): how deep it goes from its point, as the solver
    #: worked it out.
    depth: float | None = None
    #: A cut's second direction (schema 1.15): how far it goes on out of its face from its mouth, back along its way in.
    out: float = 0.0


@dataclass
class Layout:
    """Every item placed, with what the solver had to assume or couldn't do."""

    instances: dict[str, list[Instance]] = field(default_factory=dict)
    faces: dict[tuple[str, int], dict[str, Face]] = field(default_factory=dict)
    #: Declared faces that can't be used, with the issue kind and the reason.
    closed: dict[tuple[str, int], dict[str, tuple[str, str]]] = field(
        default_factory=dict
    )
    issues: list[Issue] = field(default_factory=list)
    assumptions: list[Assumption] = field(default_factory=list)
    diameters: dict[str, float] = field(default_factory=dict)  # holes: resolved, mm
    kinds: dict[str, str] = field(default_factory=dict)  # item id -> kind
    items: dict[str, Item] = field(default_factory=dict)
    #: Each hollowed body's shell item.
    shells: dict[str, Item] = field(default_factory=dict)
    #: The hollow inside each copy of a shelled block or cylinder: its bounds.
    cavities: dict[tuple[str, int], tuple[Vec, Vec]] = field(default_factory=dict)
    #: Behind each closed end of a hollowed cone or dome, whose inside takes nothing yet, the hollow's section there,
    #: where the wall's inner face would be (a block's or a cylinder's is its inner face): a cut right through the
    #: wall comes out into the hollow only within it (:func:`_check_into_hollows`).
    insides: dict[tuple[str, int, str], FlatFace] = field(default_factory=dict)
    #: The floor of a body hollowed round a side, on a ball or on a cone (revision 28, step 4's forty-sixth part): its
    #: wall over the plane touching what it stands on, its foot carried below it solid, so a cut right through it would
    #: end inside that foot (:func:`_place_on_hosts` says so).
    floors: set[tuple[str, int, str]] = field(default_factory=set)
    #: Items that couldn't be placed; what stands on them isn't placed either.
    unplaced: set[str] = field(default_factory=set)
    #: Behind the face each copy of a body with a second direction stands on (schema 1.14), the box round what it goes
    #: on into there: what a cut made before it there is filled or closed by (:func:`_check_filled`).
    behind: dict[tuple[str, int], tuple[Vec, Vec]] = field(default_factory=dict)
    #: What has been placed on each flat face so far, in the order it is made:
    #: the solver's working index, not part of what it solves to.
    footprints: dict[tuple[str, int, str], _Footprints] = field(
        default_factory=dict, compare=False, repr=False
    )
    #: Every item, in the order it is made (docs/definitions/frame.md): a
    #: hollowed body followed by its own roundings and chamfers and then its
    #: shell; every other rounding, chamfer and thread last, in the spec's order.
    order: list[str] = field(default_factory=list)
    #: Placing on a face as it stands upright, before it is moved (a turned or leaning item's): the motion that takes
    #: it onto the part, so a cut through everything or up to a face is worked out where it is (item 2b's third
    #: step). The solver's working state, not part of what it solves to.
    motion: Rigid | None = field(default=None, compare=False, repr=False)

    def issue(self, kind: str, at: str, message: str) -> None:
        found = Issue(kind, at, message)
        if found not in self.issues:  # copies on several hosts say it once
            self.issues.append(found)

    def problem(
        self, kind: str, at: str, message: str, values: Iterable[object]
    ) -> None:
        """An issue routed by what it rests on (see :func:`route`)."""
        values = list(values)
        routed = route(kind, values)
        self.issue(
            routed, at, message + (_RESTS_ON_AN_ASSUMPTION if routed != kind else "")
        )

    def assume(self, at: str, message: str) -> None:
        found = Assumption(at, message)
        if found not in self.assumptions:
            self.assumptions.append(found)

    def close(self, key: tuple[str, int], face: str, kind: str, why: str) -> None:
        self.faces.get(key, {}).pop(face, None)
        self.closed.setdefault(key, {})[face] = (kind, why)

    def values_of(self, sources: Iterable[Source]) -> list[object]:
        found: list[object] = []
        for item_id, name in sources:
            owner = self.items.get(item_id)
            if owner is not None:
                found += _flatten(owner.get(name))
        return found

    def extent(self) -> tuple[Vec, Vec] | None:
        """The bounds of every body and standing feature together."""
        boxes = [
            (i.lo, i.hi) for xs in self.instances.values() for i in xs if i.lo and i.hi
        ]
        if not boxes:
            return None
        lo = tuple(min(b[0][k] for b in boxes) for k in range(3))
        hi = tuple(max(b[1][k] for b in boxes) for k in range(3))
        return (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])


def height_of(item: Item) -> tuple[float, str] | None:
    """How far a body or standing feature rises out of what it stands on, and the field."""
    return SOLVE[item.kind].height(item)


def _outline_fields(
    item: Item, axes: tuple[str, str] | None = None, k: int | None = None
) -> tuple[str, ...]:
    """The fields an item's outline on its face comes from; with ``k``, only along that axis."""
    return SOLVE[item.kind].outline_fields(item, axes, k)


def _place_values(item: Item, axis: str | None = None) -> list[object]:
    """The values an item's position comes from; with ``axis``, only those along it (not its angle round a side,
    which is along none: a slot running past a tube's end isn't where it is round it).

    An assumed "centred" is not counted: on a symmetric face it is the best
    place there is, so whatever doesn't fit centred fits nowhere else either.
    A body at its own place (schema 1.13): its point's values (an axis not
    given is 0, which no value says) and its turns' angles.
    """
    place_at = item.get("at")
    if isinstance(place_at, At):
        orientation = item.get("orientation")
        turns = [turn.angle for turn in orientation.turns] if isinstance(orientation, Orientation) and axis is None else []
        return [*(v for a, v in place_at.axes() if v is not None and axis in (None, a)), *turns]
    place = _place_of(item)
    if place is None:
        return []
    found: list[object] = [
        p.distance for a, p in place.axes.items() if axis in (None, a)
    ]
    if place.angle is not None and axis is None:
        found.append(place.angle)
    pattern = place.pattern
    if pattern is not None:
        for name, value in [*pattern.values.items(), *pattern.counts.items()]:
            along = name[-1] if name[-2:-1] == "_" or name in ("x", "y", "z") else None
            if PATTERN_SOLVE[pattern.kind].along_its_axis and name in (
                "pitch",
                "inset",
                "count",
            ):
                along = pattern.axis
            if axis is None or along in (None, axis):
                found.append(value)
    return found


def footing_values(item: Item, axes: tuple[str, str], k: int) -> list[object]:
    """The values that set how far an item standing on a face reaches along the face's axis ``k``."""
    found = [
        v for name in _outline_fields(item, axes, k) for v in _flatten(item.get(name))
    ]
    return found + _place_values(item, axes[k])


def depends_on(item: Item) -> set[str]:
    """What must be made before an item: what it acts on, and what it says it is made after."""
    return SOLVE[item.kind].acts_on(item) | {*item.after}


def made_by(order: Sequence[str], name: str) -> tuple[str, ...]:
    """What is made once an item is, in the order made: all up to it, and it."""
    return tuple(order[: len(order) - order[::-1].index(name)]) if name in order else ()


def _check_as_of(spec: PartSpec, layout: Layout) -> None:
    """The part as it stood once an item was made (schema 1.19): that item is there and is made, and what the cut is cut
    into, or whose faces the rule names, stood by then."""
    for n, item in enumerate(spec.items):
        name = SOLVE[item.kind].as_of(item)
        if not name:
            continue
        here = pointer("items", n, "edges" if isinstance(item.get("edges"), EdgeRule) else "depth", "as_of")
        other = spec.item(name)
        if other is None or other is item:
            layout.issue("fault", here, f"no item {name!r} the part could stand as once made" if other is None else
                         f"the part as it stood before {name} was made, not after: name an item made before it")  # fmt: skip
            continue
        if not KINDS[other.kind].ordered and not SOLVE[other.kind].hollows:
            layout.issue("fault", here, f"a {other.kind} isn't made: name an item that is")
            continue
        if name not in layout.order or item.id not in layout.order:
            continue  # its own problem says why
        on, edges = item.get("on"), item.get("edges")
        named = (on.item,) if isinstance(on, On) else edges.names() if isinstance(edges, EdgeRule) else ()
        since = next((one for one in named if one in layout.order and one not in made_by(layout.order, name)), None)
        if since is not None:
            layout.issue("fault", here, f"{since} is made after {name}: name {since}, or an item made after it")


def _order(spec: PartSpec, layout: Layout) -> list[Item]:
    """The order items are made in (docs/definitions/frame.md, "The order the part is made in").

    Each time, the next item is the earliest in the spec whose dependencies
    (what it stands on or cuts into, what it is concentric with, what it
    hollows, rounds or threads, what it says it is made after) are all made;
    a rounding, a chamfer or a thread only when nothing else can be made: all
    of them last, but what is made after one. Items caught in a loop are
    reported once and left out. Iterative, so a long chain can't exhaust the
    stack.
    """
    for n, item in enumerate(spec.items):
        for k, name in enumerate(item.after):
            if name == item.id or spec.item(name) is None:
                layout.issue("fault", pointer("items", n, "after", k),
                             f"{item.id} is made after itself" if name == item.id else f"no item {name!r} to be made after")  # fmt: skip
    by_id = {item.id: item for item in spec.items}
    position = {item.id: n for n, item in enumerate(spec.items)}
    needs = {
        item.id: {n for n in depends_on(item) if n in by_id and n != item.id}
        for item in spec.items
    }
    waiting_on: dict[str, list[str]] = {}
    for item_id, wanted in needs.items():
        for other in wanted:
            waiting_on.setdefault(other, []).append(item_id)
    left = {item_id: len(wanted) for item_id, wanted in needs.items()}
    last = {item.id: SOLVE[item.kind].order_rank for item in spec.items}
    ready = [(last[i], position[i]) for i, n in left.items() if n == 0]
    heapq.heapify(ready)
    done: list[Item] = []
    while ready:
        item = spec.items[heapq.heappop(ready)[1]]
        done.append(item)
        for later in waiting_on.get(item.id, ()):
            left[later] -= 1
            if left[later] == 0:
                heapq.heappush(ready, (last[later], position[later]))
    if len(done) < len(spec.items):
        made = {item.id for item in done}
        loop = [item.id for item in spec.items if item.id not in made]
        layout.issue("fault", pointer("items"),
                     f"items depend on each other in a loop: {', '.join(loop)}")  # fmt: skip
        layout.unplaced.update(loop)
    return done


# ----------------------------------------------------------------------
# Outlines
# ----------------------------------------------------------------------
def _outline(item: Item, layout: Layout, axes: tuple[str, str]) -> tuple[Part, ...]:
    """The item's outline on the face, centred on its position, in the face's axes."""
    return SOLVE[item.kind].outline(item, layout, axes)


def _covered(item: Item, layout: Layout, face: FlatFace) -> tuple[Part, ...]:
    """What an item covers on a flat face, for its fit and what it meets: its outline; letters, their ink's box."""
    return SOLVE[item.kind].covers(item, layout, face)


def _reaches(item: Item) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """How far an extrusion or a revolution reaches back and forth along a face's two axes from the point it stands at."""
    return SOLVE[item.kind].reaches(item)


def _footing(item: Item) -> Shape | None:
    """What of an extrusion or a revolution meets the face it stands on: its outline; the end at a revolution's height 0."""
    return SOLVE[item.kind].footing(item)


def _check_shape(item: Item, at: str, layout: Layout) -> None:
    """What can't be true of an item's own sizes, wherever it is placed."""
    SOLVE[item.kind].check_shape(item, at, layout)


def _standing(item: Item, inst: Instance, up: str, layout: Layout, at: str, host: str | None,
              host_face: Face | None, host_depth: tuple[Source, ...], behind: float = 0.0,
              round_at: float | None = None) -> Instance:  # fmt: skip
    """Bounds and faces of a body or feature standing on a face (or on the origin).

    The faces get exactly the names the schema declares for the kind; the face
    joined to the host, and faces that aren't flat or can't be placed on yet,
    are closed with the reason. A standing item's far face has its own height
    of material and, at a point over its host's face, the host's material
    there too (frame.md: :class:`~forge_spec.geometry.Over`); round a side,
    the side's, line by line (:func:`_touching_plane`; into a round-ended
    tab's end, ``round_at`` degrees round from its middle). A hollowed body's
    far face has its wall alone.
    Its length runs along the first of ``inst.face_axes`` (round a round side:
    around it) and its width along the second. Going on ``behind`` its host's
    face (a second direction, schema 1.14: ``item`` its whole length, standing
    that far behind), its own material runs that far into its host's, and the
    host's under its far face adds only past it.
    """
    kind = item.kind
    entry = SOLVE[kind]
    base = inst.origin
    a1, a2 = inst.face_axes or FACE_AXES[up]
    key = (item.id, inst.index)
    joined = _opposite(up)
    lo, hi, far, fields = entry.stand(
        item, base, up, (a1, a2), key, layout, host, joined
    )
    turned = (
        turned_outline(item, layout, (a1, a2))
        if isinstance(host_face, FlatFace)
        else None
    )
    if turned is not None:
        return _standing_turned(item, inst, up, layout, at, turned, lo, hi, far, host_face, fields)
    faces = layout.faces[key]
    top_face = faces.get(far)
    hollowed = item.id in layout.shells and entry.body
    turn = _turn_value(item)
    motion: Rigid | None = None
    if turn is not None and isinstance(host_face, FlatFace):
        # Round, turned in its face or on a turned face: the same turned, its far face turned with it. Its round side
        # (a tube's bore too), a cone's side and a ball's surface are where they were: placed on as unturned, then moved
        # by its turn about its axis, its angles round it so from its own turned axes (V2-stage4b-0c.md 3.5, revision
        # 26, items 2 and 8), as the side of what stands on a turned item's face is. Its others take nothing yet.
        top_face = _turned_far(faces, far, item, turn)
        motion = _turned_motion(inst, (a1, a2), turn)
        foot = "-end" if entry.round or entry.profiled else joined  # joined to its face: closed below
        for name in [n for n in KINDS[kind].faces if n not in (far, foot) and n in faces]:
            found = faces[name]
            if (isinstance(found, (SideFace, ConeFace, BallFace)) and found.local is None
                    and getattr(found, "half", None) is None):  # fmt: skip
                faces[name] = replace(found, local=motion)
            else:  # a guard: a round item has no other face (V2-stage4b-0c.md 3.5, revision 27, item 10)
                layout.close(key, name, "unable", _TURNED_FACES.format(item.id))
    if isinstance(top_face, FlatFace) and host_face is not None and (not hollowed or _left_open(item, far, layout)):
        # A hollowed body's far face has its wall alone; left open, its rim the wall all the way down, and the host.
        sources = top_face.depth_sources + host_depth
        if isinstance(host_face, FlatFace):
            if host_face.part_axes == (top_face.axes[1], top_face.axes[0]) and host_face.turn == top_face.turn:
                # A pocket's floor round a side along x is named round the side first (pocket.md, "Round a side"): a
                # round item standing on it (its far face named as faces facing its way are) shares its names.
                top_face = _seen_swapped(top_face)
            # Faces facing the same way share their axes (FACE_AXES), so a footprint on one is one on the other; on a
            # turned face, what stands on it is turned with it.
            assert (host_face.part_axes, host_face.turn) == (top_face.axes, top_face.turn), (host_face, top_face)
            on_host = host_face.frame.on(top_face.centre)
            # Wholly over a host with the same material under all of it: that, under all of it too.
            if host_face.uniform and host_face.holds(face_footprint(top_face), on_host):
                found = add_material(top_face, max(host_face.depth_below - behind, 0.0))
            else:
                found = replace(top_face, over=Over(host_face, on_host, behind))
        elif isinstance(host_face, SideFace):  # round a side: the side's own, line by line, from the plane touching it
            plane = _touching_plane(host_face, inst, up, top_face.axes, layout, host, round_at)
            found = replace(top_face, over=Over(plane, plane.frame.on(top_face.centre)))
        else:  # on a ball or a cone: found after (_curved_footed)
            found = add_material(top_face, host_face.wall)
        faces[far] = replace(found, depth_sources=sources)
    if host is not None:
        face = "-end" if entry.round or entry.profiled else joined
        if face in KINDS[kind].faces:
            layout.close(
                key, face, "fault", f"{item.id}'s {face} face is joined to {host}"
            )
        else:  # a boss is always joined by its foot: its kind has no such face
            faces.pop(face, None)
    curved = isinstance(host_face, (SideFace, BallFace, ConeFace))
    if item.id in layout.shells and entry.body and curved:
        # Round a side, on a ball or on a cone (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-sixth part): hollowed
        # as it stands on a flat face, its hollow's floor its wall above the plane touching what it stands on at its
        # point, which is under that plane all round: its foot, carried below, is solid. That end isn't there to open,
        # and its inside takes nothing, for now.
        shell = layout.shells[item.id]
        opened = shell.get("open")
        foot = "-end" if entry.round or entry.profiled else joined
        if not entry.hollow_over_foot:
            layout.issue("unable", pointer("items", list(layout.items).index(shell.id)),
                         f"{item.id} stands round a side, on a ball or on a cone: its hollow would reach below the plane "
                         "touching what it stands on; Forge hollows a ball or a dome standing on a flat face, for "
                         "now")  # fmt: skip
        elif isinstance(opened, Faces) and foot in opened.faces:
            layout.issue("fault", pointer("items", list(layout.items).index(shell.id), "open"),
                         f"{item.id} stands round a side, on a ball or on a cone, its foot carried into it: it has no "
                         f"{foot} to leave open")  # fmt: skip
        elif isinstance(host_face, SideFace) and not host_face.outward and _hollow_into_bore(
                item, shell, host_face, lo, hi, up, layout, "+end" if entry.round or entry.profiled else up):  # fmt: skip
            pass
        else:
            _hollow(item, key, lo, hi, up, layout, fields if entry.shell_fields else {})
            # Its inside and an open end's rim take things, as on a flat face (its forty-sixth part), placed on as it
            # stands upright, moved with it; its floor, over its foot, nothing right through it.
            if f"inner {foot}" in faces:
                layout.floors.add((item.id, inst.index, f"inner {foot}"))
    elif item.id in layout.shells and entry.body and (turn is None or motion is not None):
        _hollow(item, key, lo, hi, up, layout, fields if entry.shell_fields else {})
        if motion is not None:
            # Round, turned with its face (V2-stage4b-0c.md 3.5, revision 26, item 8): hollowed as it stands unturned,
            # which is the same hollow, its inside faces then placed on as unturned and moved by its turn about its axis,
            # as its round side is; its far face over the hollow its wall, turned with it; the rim of an open end
            # takes nothing, as a turned box's doesn't.
            for name, found in list(faces.items()):
                if name.startswith("inner ") and isinstance(found, FlatFace):
                    faces[name] = _moved(found, motion)
                elif name.startswith("inner ") and isinstance(found, (SideFace, ConeFace)) and found.local is None:
                    faces[name] = replace(found, local=motion)
    for name in KINDS[kind].faces:
        if (
            name.startswith("inner ")
            and name not in faces
            and name not in layout.closed.get(key, {})
        ):
            layout.close(
                key,
                name,
                "fault",
                f"only a hollowed {kind} has inner faces; nothing hollows {item.id}",
            )
    return Instance(
        inst.item, inst.index, base, _dir(up), inst.host, inst.face_axes, lo, hi
    )


def opened_faces(opened: object) -> tuple[str, ...]:
    """The faces a shell's ``open`` leaves open (none where it says none)."""
    return tuple(opened.faces) if isinstance(opened, Faces) else ()


def _left_open(item: Item, name: str, layout: Layout) -> bool:
    """Whether the shell hollowing ``item`` leaves its face ``name`` open (its rim: shell.md, "The rim")."""
    shell = layout.shells.get(item.id)
    opened = shell.get("open") if shell is not None else None
    return isinstance(opened, Faces) and name in opened.faces


#: Why a turned item's faces take nothing.
_TURNED_FACES = (
    "{} is turned in, or leans on, the face it is on: Forge places on such an item's faces in a later move"
)
#: Why a turned item's far face takes nothing.
_TURNED_FAR = "{} stands turned round a side, on a ball or on a cone: Forge places on its far face in a later move"


def _turn_value(item: Item) -> Value | None:
    """An item's turn in its face's plane as placed: its own, and the turn of a turned face it is on (:func:`as_placed`)."""
    place = _place_of(item)
    return None if place is None else place.turn


def _turned_far(faces: dict[str, Face], far: str, item: Item, turn: Value) -> FlatFace | None:
    """A standing item's far face turned with it (schema 1.4): its axes turned in its plane by the item's turn, as placed."""
    face = faces.get(far)
    if not isinstance(face, FlatFace):
        return None
    turned = replace(face, turn=degrees(turn), turn_sources=((item.id, "place"),))
    faces[far] = turned
    return turned


def _standing_turned(item: Item, inst: Instance, up: str, layout: Layout, at: str, turned: Shape, lo: Vec,
                     hi: Vec, far: str = "", host_face: Face | None = None,
                     fields: Mapping[str, str] | None = None) -> Instance:  # fmt: skip
    """A body or feature standing turned in its face's plane, or leaning on it: its bounds the box round it turned, or
    round it leaning (its foot's section and its far end's cross-section), its faces closed but a turned one's far face
    (schema 1.4): turned with it, its height of material under it and, wholly over a host with the same material under
    all of it, the host's too; partly off it, or on any other, it is closed for now. A turned block hollowed (step 5.1):
    hollowed as it stands upright, then every face of it, its far face and its inside faces too, turned with it. A
    leaning block hollowed (step 5.5): hollowed as it stands upright, its floor raised clear of the face it leans on
    (:func:`_leaning_hollow`), then every face of it leaned with it, the material under its inside floor its own back
    along its axis to that face."""
    key = (item.id, inst.index)
    a1, a2 = inst.face_axes or FACE_AXES[up]
    lean = lean_of(item, (a1, a2)) if leaning(item) else None
    if lean is not None and inst.direction is not None:
        low, high = _leaning_bounds(item, inst, lean, layout, (a1, a2))
    else:
        (l1, l2), (h1, h2) = turned.box()
        low, high = list(lo), list(hi)
        for axis, (a, b) in ((a1, (l1, h1)), (a2, (l2, h2))):
            k = _INDEX[axis]
            low[k], high[k] = inst.origin[k] + a, inst.origin[k] + b
    faces = layout.faces.setdefault(key, {})
    for name in [name for name in faces if name not in KINDS[item.kind].faces]:
        faces.pop(name)  # a boss is always joined by its foot: its kind has no such face
    turn = _turn_value(item) if lean is None else None
    hollowed = turn is not None and item.id in layout.shells and SOLVE[item.kind].body
    # Leaning, not turned (1b's step 5, with item 2b): its far face placed on as with it upright, then leaned so; a
    # leaning block hollowed (step 5.5) so too.
    shelled = item.id in layout.shells and SOLVE[item.kind].body
    # A leaning cylinder hollowed so too (V2-stage4b-0c.md 3.5, revision 26, item 3): its floor its end opposite its
    # far one.
    leaned = (_leaning_motion(inst, lean, up) if lean is not None and inst.direction is not None
              and (not shelled or SOLVE[item.kind].turnable(item, layout, (a1, a2)) is not None
                   or SOLVE[item.kind].axial) else None)  # fmt: skip
    own_turn = _turn_value(item) if lean is not None else None
    if leaned is not None and lean is not None and own_turn is not None:
        # Turned in its face and leaning (V2-stage4b-0c.md 3.5, revision 27, item 9): placed on as with it upright and
        # unturned, its lean then along its own axis unturned, then leaned so and turned; leaning along its turned
        # axis after the turn is the same motion.
        lean = _unturned(lean, own_turn)
        leaned = _turned_motion(inst, (a1, a2), own_turn).after(_leaning_motion(inst, lean, up))
    joined = _opposite(up)
    floor_end = _OTHER_END.get(far, joined)  # its hollow's floor: a cylinder's near end, a box's face it stands on
    if hollowed:  # step 5.1: its hollow made as it stands upright (its faces so), all of it then turned below
        _hollow(item, key, lo, hi, up, layout, dict(fields or {}))
    floor = None  # a leaning block's or cylinder's hollow (step 5.5): the material under its inside floor's middle
    if leaned is not None and lean is not None and shelled:
        floor = _leaning_hollow(item, key, inst, lo, hi, up, (a1, a2), lean, layout, dict(fields or {}), floor_end)
        hollowed = True
    top = _turned_far(faces, far, item, turn) if turn is not None and far in faces and not hollowed else None
    motion = _turned_motion(inst, (a1, a2), turn) if turn is not None else None
    if top is not None and motion is not None and top.drawn_about is not None:
        # An outline's end (an extrusion's): the middle of the box round its outline turned with it about its point,
        # its outline the same in its own turned axes (V2-stage4b-0c.md 3.5, revision 26, item 7).
        top = replace(top, centre=motion.point(top.centre))
        faces[far] = top
    opened = layout.shells[item.id].get("open") if hollowed else None
    left_open = opened.faces if isinstance(opened, Faces) else ()
    if SOLVE[item.kind].profiled or SOLVE[item.kind].round:
        joined = "-end"  # an outline pushed or turned, or a rod, is joined to its face by its -end
    for name in KINDS[item.kind].faces:
        found = faces.get(name)
        if (top is not None and name == far) or name in layout.closed.get(key, {}):
            continue
        if leaned is not None and lean is not None and isinstance(found, FlatFace) and name.startswith("inner "):
            # Inside a leaning block's hollow (step 5.5): as upright, leaned so; under its floor, its own material back
            # along its axis to the face it leans on.
            if name == f"inner {floor_end}" and floor is not None:
                found = replace(found, depth_below=floor, depth_model=Slant(lean.way, lean.tan))
            faces[name] = _moved(found, leaned)
        elif leaned is not None and lean is not None and isinstance(found, SideFace) and not found.outward \
                and name.startswith("inner ") and hollowed:  # fmt: skip
            # Inside a leaning cylinder's hollow (item 3): its side, as upright, all of it above its raised floor and so
            # clear of the face it leans on, leaned so.
            faces[name] = replace(found, local=leaned)
        elif leaned is not None and lean is not None and name == far and isinstance(found, FlatFace) and hollowed:
            # A leaning block's far face over its hollow: its wall under it (step 5.5); its rim, left open: its own wall,
            # from each point back along its axis to the face it leans on, as under a solid one's far face.
            if name in left_open:
                off = [found.centre[_INDEX[a]] - inst.origin[_INDEX[a]] for a in (a1, a2)]  # from its axis
                found = replace(found, depth_model=Slant(lean.way, lean.tan), over=None,
                                depth_below=found.depth_below - lean.tan * (off[0] * lean.way[0] + off[1] * lean.way[1]))  # fmt: skip
            faces[name] = _moved(found, leaned)
        elif leaned is not None and lean is not None and hollowed and isinstance(found, FlatFace) and name in left_open and name != joined:
            faces[name] = _moved(found, leaned)  # a side's rim: what of it is clear of its foot already (_hollow)
        elif leaned is not None and lean is not None and name == far and isinstance(found, FlatFace) \
                and found.axes == (a1, a2):  # fmt: skip
            # The material under it is its own: from each point back along its axis to the face it leans on.
            faces[name] = _moved(replace(found, depth_model=Slant(lean.way, lean.tan), over=None), leaned)
        elif leaned is not None and lean is not None and isinstance(found, FlatFace) and name != joined \
                and up[1] in found.axes:  # fmt: skip
            # A side: its upright side where it is clear of its foot, leaned so (V2-stage4b-0c.md 3.3, a leaning item's
            # sides).
            side = _clear_of_foot(found, up, (a1, a2), lean, lo, hi)
            if side is None:
                layout.close(key, name, "fault", _LEANS_SO_FAR.format(item.id, f"{name} side"))
            else:
                faces[name] = _moved(side, leaned)
        elif leaned is not None and lean is not None and isinstance(found, SideFace) and found.outward \
                and found.half is None and found.axis == up[1]:  # fmt: skip
            # Its round side: as upright where it is clear of its foot, leaned so (V2-stage4b-0c.md 3.3, a leaning
            # item's sides).
            rise = found.radius * lean.tan
            if found.length <= rise:
                layout.close(key, name, "fault", _LEANS_SO_FAR.format(item.id, "side"))
            else:
                step = rise if up[0] == "+" else 0.0  # its foot at its start, or at its far end
                lift = _dir("+" + up[1])
                start = (found.start[0] + lift[0] * step, found.start[1] + lift[1] * step,
                         found.start[2] + lift[2] * step)  # fmt: skip
                faces[name] = replace(found, start=start, length=found.length - rise, local=leaned)
        elif (motion is not None or leaned is not None) and name == joined and inst.host is not None:
            layout.close(key, name, "fault", f"{item.id}'s {name} face is joined to {inst.host[0]}")
        elif motion is not None and isinstance(found, FlatFace) and (hollowed or not name.startswith("inner ")):
            # Its other faces are its own, turned with it (1b's third move, step 2): placed on as upright, then turned.
            faces[name] = _moved(found, motion)
        elif motion is not None and isinstance(found, SideFace) and found.half is not None and found.local is None:
            # A turned round-ended tab's end (half a rod: revision 28, step 4): placed on as upright, then turned.
            faces[name] = replace(found, local=motion)
        else:  # a guard: every face a turned or leaning item has is one of the above (revision 27, item 10)
            layout.close(key, name, "unable", _TURNED_FACES.format(item.id))
    if top is not None:
        _far_material(item, inst, top, host_face, layout)
    if item.id in layout.shells and not hollowed:  # a guard: only a block or a cylinder is hollowed leaning
        layout.issue("unable", at, f"Forge hollows a leaning block or cylinder, not yet a leaning {item.kind}")
    return Instance(inst.item, inst.index, inst.origin, _dir(up), inst.host, inst.face_axes,
                    (low[0], low[1], low[2]), (high[0], high[1], high[2]), inst.direction)  # fmt: skip


#: A cylinder's end, by its other.
_OTHER_END = {"+end": "-end", "-end": "+end"}


def _hollow_into_bore(item: Item, shell: Item, face: SideFace, lo: Vec, hi: Vec, up: str, layout: Layout,
                      far: str) -> bool:  # fmt: skip
    """A body hollowed standing in a bore (round a side from within): the bore's wall rises from the plane touching it
    at the body's point, round it, ``R - sqrt(R^2 - x^2)`` at ``x`` across; where that is past the hollow's floor under
    the hollow's edge, the hollow would run into the wall the body stands on (a fuzz's cylinder in a tube's bore,
    hollowed, built with its hollow in the tube's wall: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fourth part).
    Asked about; whether it was."""
    thickness, floor_value = shell.get("thickness"), shell.get("floor")
    if not isinstance(thickness, Value):
        return False
    t = mm(thickness)
    opened = shell.get("open")
    floor = mm(floor_value) if isinstance(floor_value, Value) and isinstance(opened, Faces) and far in opened.faces else t
    k_up, k_axis = _INDEX[up[1]], _INDEX[face.axis]
    across = 3 - k_up - k_axis
    half = (hi[across] - lo[across]) / 2 - t
    r = face.radius
    rise = r - math.sqrt(r * r - half * half) if 0.0 < half < r else (r if half >= r else 0.0)
    if rise < floor - EPS:
        return False
    values = [thickness, *([floor_value] if isinstance(floor_value, Value) else []),
              *_item_values(item, *_outline_fields(item)), *layout.values_of(face.radius_sources)]  # fmt: skip
    layout.problem("question", pointer("items", list(layout.items).index(shell.id)),
                   f"{item.id} stands in a bore, hollowed: the bore's wall rises {rise:.3g} mm from the plane touching "
                   f"it at {item.id}'s point, under its hollow's edge, past the {floor:g} mm of its floor there: the "
                   f"hollow would run into it. Should its floor be thicker, or {item.id} narrower?", values)  # fmt: skip
    return True


#: Said of a leaning item's side where the band along its foot is all of it.
_LEANS_SO_FAR = "{} leans so far that its foot reaches all the way up its {}: none of it is clear of its foot to take anything"


def _leaning_hollow(item: Item, key: tuple[str, int], inst: Instance, lo: Vec, hi: Vec, up: str, axes: tuple[str, str],
                    lean: Lean, layout: Layout, fields: Mapping[str, str], floor_end: str) -> float | None:  # fmt: skip
    """A leaning block or cylinder hollowed (V2-stage4b-0c.md 3.3, step 5.5; 3.5, revision 26, item 3; shell.md): its
    hollow as with it upright, its floor (``floor_end``: a box's face it stands on, a cylinder's near end)
    raised by as much as the face it leans on rises under the hollow's far side along its lean (its half size along
    its lean less its wall there, times its tilt's tan), so that the floor is its thickness where it is thinnest,
    measured along its axis. The material under its inside floor's middle, back along its axis to that face (it is
    ``tan`` less for each millimetre the way it leans); None where it isn't hollowed."""
    shell = layout.shells[item.id]
    thickness_value, floor_value = shell.get("thickness"), shell.get("floor")
    if not isinstance(thickness_value, Value):
        return None
    opened = shell.get("open")
    open_faces = set(opened.faces) if isinstance(opened, Faces) else set()
    t = mm(thickness_value)
    f = mm(floor_value) if isinstance(floor_value, Value) else t
    k = _INDEX[axes[0] if lean.along_first else axes[1]]
    sign = 1.0 if lean.way[0] + lean.way[1] > 0 else -1.0
    towards = ("+" if sign > 0 else "-") + "xyz"[k]

    def wall(name: str) -> float:  # as Hollowing.wall: none where open, the floor's opposite an opening
        return 0.0 if name in open_faces else f if _opposite(name) in open_faces else t

    reach = max((hi[k] - lo[k]) / 2 - wall(towards), 0.0)  # the hollow's far side along its lean, from its axis
    rise = reach * lean.tan
    j = _INDEX[up[1]]
    low, high = list(lo), list(hi)
    if up[0] == "+":
        low[j] += rise
    else:
        high[j] -= rise
    _hollow(item, key, (low[0], low[1], low[2]), (high[0], high[1], high[2]), up, layout, fields,
            lambda face: _clear_of_foot(face, up, axes, lean, lo, hi))  # fmt: skip
    cavity = layout.cavities.get(key)
    if cavity is None:
        return None
    middle = sign * ((cavity[0][k] + cavity[1][k]) / 2 - inst.origin[k])  # its middle along its lean, from its axis
    return wall(floor_end) + (reach - middle) * lean.tan


def _clear_of_foot(face: FlatFace, up: str, axes: tuple[str, str], lean: Lean, lo: Vec, hi: Vec) -> FlatFace | None:
    """A leaning box's side (V2-stage4b-0c.md 3.3, a leaning item's sides): the side it has upright, less the band
    along its foot as high as its foot rises on the low side, its half size along its lean times its tilt's tan. Above
    that its cross-section is wholly clear of the face it leans on, and the side is its upright one leaned, with the
    box's own size across under all of it. None where the band is all of it."""
    k = _INDEX[axes[0] if lean.along_first else axes[1]]
    rise = (hi[k] - lo[k]) / 2 * lean.tan
    j = face.axes.index(up[1])
    if 2.0 * face.half[j] <= rise:
        return None
    half = (face.half[0] - rise / 2, face.half[1]) if j == 0 else (face.half[0], face.half[1] - rise / 2)
    lift = _dir(up)
    return replace(face, centre=(face.centre[0] + lift[0] * rise / 2, face.centre[1] + lift[1] * rise / 2,
                                 face.centre[2] + lift[2] * rise / 2), half=half)  # fmt: skip


def _unturned(lean: Lean, turn: Value) -> Lean:
    """A lean along an item's own axis turned in its face, as with the item unturned: its way along the face's axes."""
    c, s = _turn(degrees(turn))
    w1, w2 = lean.way
    return replace(lean, way=(round(c * w1 + s * w2) + 0.0, round(c * w2 - s * w1) + 0.0))


def _leaning_motion(inst: Instance, lean: Lean, up: str) -> Rigid:
    """A leaning item's own motion (1b's step 5, with item 2b): the turn about the line through its point square to its
    face's normal and the way it leans, by its tilt, which takes it upright to as it leans; its direction is the
    normal so moved."""
    a1, a2 = inst.face_axes or FACE_AXES[up]
    e1, e2, n = _axis_vec(a1), _axis_vec(a2), _dir(up)
    w = tuple(lean.way[0] * e1[k] + lean.way[1] * e2[k] for k in range(3))
    axis = (n[1] * w[2] - n[2] * w[1], n[2] * w[0] - n[0] * w[2], n[0] * w[1] - n[1] * w[0])
    return Rigid.turn_about(inst.origin, axis, lean.c, lean.s)


def _turned_motion(inst: Instance, axes: tuple[str, str], turn: Value) -> Rigid:
    """A turned item's own motion: its turn about the line through its point square to its face, from the face's
    first axis towards its second."""
    e1, e2 = _axis_vec(axes[0]), _axis_vec(axes[1])
    square = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
    return Rigid.turn_about(inst.origin, square, *_turn(degrees(turn)))


def _moved(face: FlatFace, motion: Rigid) -> FlatFace:
    """A face found upright, moved by its item's motion (after any it has of its own)."""
    return replace(face, centre=motion.point(face.centre),
                   local=motion if face.local is None else motion.after(face.local))  # fmt: skip


def _far_material(item: Item, inst: Instance, top: FlatFace, host_face: Face | None, layout: Layout) -> None:
    """The material under a turned item's far face: its own height and, where its outline turned as it is in its face
    lies wholly on a host with the same material under all of it, the host's under all of it too. Over any other flat
    face, or partly off one, its host's where it is over it (:class:`Over`, turned from the host's axes: V2-stage4b-0c.md
    3.3, step 5), as with it upright. On a turned or leaning item's face it stands as on that face upright, and its far
    face is moved with it, the host's material read so (``host_face`` is that face upright: V2-stage4b-0c.md 3.5,
    revision 26, item 6). Round a side, on a ball or on a cone, where nothing is turned (a fault first), closed."""
    key = (item.id, inst.index)
    if host_face is None:  # the first body, turned on the origin: its own height is all there is
        return
    if not isinstance(host_face, FlatFace):
        layout.close(key, top.name, "unable", _TURNED_FAR.format(item.id))
        return
    if not host_face.uniform:
        _far_over(top, host_face, layout, key)
        return
    own = degrees(_turn_value(item)) - host_face.turn  # type: ignore[arg-type]
    sizes = SOLVE[item.kind].turnable(item, layout, host_face.part_axes)
    if sizes is not None:
        h1, h2, r = sizes
        unturned = Shape.rect((0.0, 0.0), (h1, h2), (r, r, r, r))
    else:  # an extrusion's outline, about its point
        swept = SOLVE[item.kind].turned_shape(item, layout, host_face.part_axes)
        assert swept is not None
        unturned = swept
    foot = unturned.turned(*_turn(own))
    if not host_face.holds(foot, host_face.frame.on(inst.origin)):
        _far_over(top, host_face, layout, key)
        return
    found = add_material(top, host_face.depth_below)
    layout.faces[key][top.name] = replace(found, depth_sources=top.depth_sources + host_face.depth_sources)


def _far_over(top: FlatFace, host_face: FlatFace, layout: Layout, key: tuple[str, int]) -> None:
    """A turned item's far face over its host's material where it is over its host's face (frame.md)."""
    over = Over(host_face, host_face.frame.on(top.centre))
    layout.faces[key][top.name] = replace(top, over=over, depth_sources=top.depth_sources + host_face.depth_sources)


def _leaning_bounds(item: Item, inst: Instance, lean: Lean, layout: Layout,
                    axes: tuple[str, str]) -> tuple[list[float], list[float]]:  # fmt: skip
    """The box round a leaning boss, post, block or cylinder: its foot (its cross-section's section by its face, about its
    point) and its far end (its cross-section square to its direction, its height along it from its point)."""
    assert inst.direction is not None
    p, u = inst.origin, inst.direction
    e1, e2 = _axis_vec(axes[0]), _axis_vec(axes[1])
    w = tuple(lean.way[0] * e1[k] + lean.way[1] * e2[k] for k in range(3))  # the lean's way, in the face
    across = (-lean.way[1], lean.way[0])
    q = tuple(across[0] * e1[k] + across[1] * e2[k] for k in range(3))  # in the face, square to the lean
    n = inst.normal
    tilted = tuple(lean.c * w[k] - lean.s * n[k] for k in range(3))  # the lean's way square to its direction
    rises = SOLVE[item.kind].height(item)  # its height (a cylinder's length) along its direction
    height = rises[0] if rises is not None else 0.0
    top = tuple(p[k] + height * u[k] for k in range(3))
    sizes = SOLVE[item.kind].turnable(item, layout, axes)
    if sizes is not None:  # a post: its half sizes along and across its lean
        along, other = (sizes[0], sizes[1]) if lean.along_first else (sizes[1], sizes[0])
        points = [tuple(c[k] + i * a * x[k] + j * b * y[k] for k in range(3))
                  for c, a, x in ((p, along * lean.stretch, w), (top, along, tilted))
                  for b, y in ((other, q),) for i in (-1, 1) for j in (-1, 1)]  # fmt: skip
        low = [min(pt[k] for pt in points) for k in range(3)]
        high = [max(pt[k] for pt in points) for k in range(3)]
        return low, high
    r = SOLVE[item.kind].outline(item, layout, axes)[0].half[0]
    low, high = [0.0] * 3, [0.0] * 3
    for k in range(3):
        foot = fs.hypot(r * lean.stretch * w[k], r * q[k])
        cap = r * math.sqrt(max(1.0 - u[k] * u[k], 0.0))
        low[k], high[k] = min(p[k] - foot, top[k] - cap), max(p[k] + foot, top[k] + cap)
    return low, high


def _hollow(item: Item, key: tuple[str, int], lo: Vec, hi: Vec, up: str, layout: Layout,
            fields: Mapping[str, str], side: Callable[[FlatFace], FlatFace | None] | None = None) -> None:  # fmt: skip
    """Apply a shell: open faces closed but for their rims, walls as the material, and the inside faces. ``side``: what of
    a side of its takes things, a leaning body's (:func:`_clear_of_foot`)."""
    shell = layout.shells[item.id]
    shell_at = pointer("items", list(layout.items).index(shell.id))
    thickness_value, floor_value = shell.get("thickness"), shell.get("floor")
    opened = shell.get("open")
    open_faces = set(opened.faces) if isinstance(opened, Faces) else set()
    if not isinstance(thickness_value, Value):
        return
    t = mm(thickness_value)
    f = mm(floor_value) if isinstance(floor_value, Value) else t
    entry = SOLVE[item.kind]
    if not entry.hollowable:
        layout.issue("unable", shell_at,
                     f"Forge hollows blocks, cylinders, cones and balls for now, not {_one(item.kind)}")  # fmt: skip
        return
    outer = entry.open_faces_allowed(item)
    bad = sorted(open_faces - outer)
    if bad:
        layout.issue("fault", shell_at + pointer("open"),
                     f"a shell of {item.id} can leave open {sorted(outer) or 'nothing'}, not {bad}")  # fmt: skip
        return
    opposite = {"+end": "-end", "-end": "+end"}
    floored = [o for o in open_faces if opposite.get(o, _opposite(o)) not in open_faces]
    if isinstance(floor_value, Value):
        fault = entry.floor_fault(item, outer, open_faces, floored, shell)
        if fault is not None:
            layout.issue("fault", shell_at + pointer("floor"), fault)
            return
    walls = ((shell.id, "thickness"), (shell.id, "floor"))
    # (One joined to what it stands on is no face, open or not.)
    opening = {name: layout.faces[key].pop(name) for name in sorted(open_faces) if name in layout.faces.get(key, {})}
    how = Hollowing(shell, shell_at, t, f, thickness_value, floor_value, frozenset(open_faces), walls)
    entry.hollow(item, key, lo, hi, up, layout, dict(fields), how)
    cavity, rounded = layout.cavities.get(key), _rounded_before(item, up, layout)
    for name, face in opening.items():
        # The rim it leaves of an open face (shell.md, "The rim"): a ring round a cylinder's mouth, a frame round a
        # block's.
        if side is not None and isinstance(face, FlatFace) and up[1] in face.axes:
            clear = side(face)
            if clear is None:
                layout.close(key, name, "fault", _LEANS_SO_FAR.format(item.id, f"{name} side"))
                continue
            face = clear
        rim = entry.rim(item, face, how, cavity, rounded) if isinstance(face, FlatFace) else None
        if rim is not None:
            rim = replace(rim, axis_sources=tuple(s + walls for s in rim.axis_sources))  # type: ignore[arg-type]
            if cavity is not None and not isinstance(rim.depth_model, Turned):
                # How far down from it the hollow runs, and whether a wall shuts it there (under a sloping wall's rim,
                # the wall's section says).
                k = _INDEX[rim.normal[1]]
                rim = replace(rim, well=cavity[1][k] - cavity[0][k], shut=("-" if name[0] == "+" else "+") + name[1:] not in open_faces)
            layout.faces[key][name] = rim
            continue
        layout.close(key, name, "fault", f"{shell.id} leaves {item.id}'s {name} open, and no wall beside it: nothing is "
                     "left there to place on")  # fmt: skip


def _rounded_before(item: Item, up: str, layout: Layout) -> dict[frozenset[str], tuple[float, bool]]:
    """A hollowed body's own edges rounded or bevelled, each by its two faces: how much, and whether bevelled. Those
    between two walls are made before the hollow, which follows them (frame.md, "The order")."""
    found: dict[frozenset[str], tuple[float, bool]] = {}
    for other in layout.items.values():
        edges, radius = other.get("edges"), other.get("radius")
        size = other.get("size") if radius is None else radius
        if isinstance(edges, EdgeSet) and edges.of == item.id and edges.which != "joint" and isinstance(size, Value):
            for pair in edges_named(item, edges.which, up, None, None):
                found.setdefault(frozenset(pair), (mm(size), radius is None))
    return found


# ----------------------------------------------------------------------
# Positions on a face
# ----------------------------------------------------------------------
def _host_faces(on: On, layout: Layout, at: str) -> list[tuple[int, Face]] | None:
    if on.item in layout.unplaced:
        return None  # its own problem says why; what stands on it waits
    hosts = layout.instances.get(on.item)
    if hosts is None:
        kind = layout.kinds.get(on.item)
        if kind is not None and SOLVE[kind].rounding:
            layout.issue("unable", at + pointer("on", "item"),
                         f"{on.item} is a {kind}: Forge doesn't place on a rounding's or a bevel's own face yet; its "
                         "place can be told from a face beside it")  # fmt: skip
            return None
        layout.issue(
            "fault", at + pointer("on", "item"), f"no item {on.item!r} to stand on"
        )
        return None
    kind = layout.kinds[on.item]
    declared = KINDS[kind].faces
    if on.face not in declared:
        layout.issue("fault", at + pointer("on", "face"),
                     f"a {kind}'s faces are {list(declared)}, not {on.face!r}" if declared
                     else f"nothing stands on or cuts into a {kind}")  # fmt: skip
        return None
    found: list[tuple[int, Face]] = []
    for index, _ in enumerate(hosts):
        key = (on.item, index)
        face = layout.faces.get(key, {}).get(on.face)
        if face is None:
            issue, why = layout.closed.get(key, {}).get(on.face) or (
                "unable", f"Forge can't place on the {on.face} face of a {kind} yet")  # fmt: skip
            layout.issue(issue, at + pointer("on", "face"), why)
            return None
        found.append((index, face))
    return found


def _along(
    position: AxisPosition,
    half: float,
    foot: float,
    extent: tuple[float, float] | None = None,
) -> float:
    """Where along one axis of a face an item's point is, from the face's centre.

    Measured from an edge to the item's edge, its ``foot`` either way, or, for
    an outline not centred on its point (an extrusion's), its ``extent``:
    how far it reaches back and forth from its point.
    """
    if position.mode == "centred" or position.distance is None:
        return 0.0
    distance = mm(position.distance)
    if position.mode == "offset":
        return distance
    lo, hi = extent if extent is not None else (-foot, foot)
    if position.to != "edge":
        lo = hi = 0.0
    if position.side and position.side[0] == "-":
        return -half + distance - lo
    return half - distance - hi


def _face_position(place: Place | None, face: FlatFace, item: Item, layout: Layout, at: str,
                   turned: Shape | None = None) -> list[tuple[float, float]] | None:  # fmt: skip
    """Positions on a flat face, in the face's axes, relative to its centre (a ``turned`` outline measured to its edge by
    how far it reaches back and forth along each axis)."""
    a1, a2 = face.axes
    f1, f2 = bbox(_outline(item, layout, face.axes))
    reaches = _reaches(item)
    if turned is not None:
        (l1, l2), (h1, h2) = turned.box()
        reaches = ((l1, h1), (l2, h2))
    axes = place.axes if place else {}
    pattern = place.pattern if place else None
    for axis in axes:
        if axis not in face.axes:
            layout.issue("fault", at + pointer("place", axis),
                         f"{axis} doesn't lie in face {face.name}; it has {a1} and {a2}")  # fmt: skip
            return None
    fixed_by_pattern: set[str] = set()
    if pattern is not None:
        here = at + pointer("place", "pattern", pattern.kind)
        for template in PATTERN_SOLVE[pattern.kind].axis_names:
            for axis in "xyz":
                name = template.format(axis)
                if axis not in face.axes and (
                    name in pattern.values or name in pattern.counts
                ):
                    layout.issue("fault", here + pointer(name),
                                 f"{name} runs along {axis}, which face {face.name} doesn't have; it has {a1} and {a2}")  # fmt: skip
                    return None
        fixed_by_pattern = PATTERN_SOLVE[pattern.kind].fixed_axes(pattern, a1, a2)
    for axis in sorted(set(axes) & fixed_by_pattern):
        assert pattern is not None
        layout.issue("fault", at + pointer("place", axis),
                     f"the {pattern.kind} pattern sets where copies are along {axis}; leave place.{axis} out")  # fmt: skip
        return None
    anchor: list[float] = []
    for k, (axis, half, foot) in enumerate(
        ((a1, face.half[0], f1), (a2, face.half[1], f2))
    ):
        position = axes.get(axis)
        if position is None:
            if axis not in fixed_by_pattern:
                layout.assume(
                    at,
                    f"{item.id}: centred along {axis} on {face.name}; the brief doesn't say where",
                )
            anchor.append(0.0)
            continue
        if not position.to_given:
            layout.assume(at, f"{item.id}: measured from the {position.side} edge to its centre, along {axis}; "
                          "the brief doesn't say to its centre or its near edge")  # fmt: skip
        anchor.append(
            _along(position, half, foot, None if reaches is None else reaches[k])
        )
    if pattern is not None and PATTERN_SOLVE[pattern.kind].round:
        for axis in sorted(axes):
            if axes[axis].mode == "side" and axes[axis].to == "edge":
                layout.issue("fault", at + pointer("place", axis, "to"),
                             f"a {pattern.kind} of copies is placed by its centre: measure from the edge to its "
                             'centre ("to": "centre")')  # fmt: skip
                return None
    offsets = (
        _pattern_offsets(pattern, face, item, layout, at) if pattern else [(0.0, 0.0)]
    )
    if offsets is None:
        return None
    if pattern and PATTERN_SOLVE[pattern.kind].at_the_corners:
        return offsets
    if pattern is not None and not PATTERN_SOLVE[pattern.kind].round:
        # From an edge, a row, grid or rectangle is measured to its nearest
        # copy, as a brief means "the first hole 5 mm from the edge"; centred
        # or offset, to its centre (docs/definitions/place.md).
        for k, axis in enumerate((a1, a2)):
            position = axes.get(axis)
            if position is not None and position.mode == "side":
                along = [o[k] for o in offsets]
                anchor[k] -= (
                    min(along) if (position.side or "+").startswith("-") else max(along)
                )
    if pattern and PATTERN_SOLVE[pattern.kind].pinned_along_axis and pattern.axis:
        k = 0 if pattern.axis == a1 else 1
        return [(o[0], anchor[1]) if k == 0 else (anchor[0], o[1]) for o in offsets]
    return [(anchor[0] + du, anchor[1] + dv) for du, dv in offsets]


def _pattern_offsets(pattern: Pattern, face: FlatFace, item: Item, layout: Layout,
                     at: str) -> list[tuple[float, float]] | None:  # fmt: skip
    a1, a2 = face.axes
    here = at + pointer("place", "pattern", pattern.kind)
    v = {
        name: degrees(value) if name in PATTERN_ANGLES else mm(value)
        for name, value in pattern.values.items()
    }
    n = {name: count.n for name, count in pattern.counts.items()}
    total = math.prod(c for name, c in n.items() if name != "each")
    if total > MAX_COPIES:
        layout.issue(
            "unable",
            here,
            f"{total} copies: Forge places at most {MAX_COPIES:,} of one item",
        )
        return None
    if n.get("each", 1) != 1:
        layout.issue("unable", here,
                     f"{n['each']} at each position: Forge places one per position for now")  # fmt: skip
        return None

    def need(*names: str) -> bool:
        missing = [x for x in names if x not in v and x not in n]
        if missing:
            layout.issue(
                "fault", here, f"this pattern on face {face.name} needs {missing}"
            )
            return False
        return True

    return PATTERN_SOLVE[pattern.kind].offsets(
        pattern, face, item, layout, here, v, n, need, a1, a2
    )


def _check_overlaps(item: Item, parts: Sequence[Part], positions: Sequence[tuple[float, float]],
                    layout: Layout, at: str, first: int, values: Sequence[object]) -> None:  # fmt: skip
    """No two copies of an item overlap or land on each other, unless the brief says so."""
    pair = copies_overlap(parts, positions)
    if pair is None:
        _check_touching_apart(item, parts, positions, layout, at, first, values)
        return
    i, j = pair
    (u1, u2), (w1, w2) = positions[i], positions[j]
    how = "land on each other" if fs.hypot(u1 - w1, u2 - w2) <= EPS else "overlap"
    layout.problem(
        "question",
        at,
        f"copies {first + i + 1} and {first + j + 1} of {item.id} {how}",
        values,
    )


def _check_touching_copies(item: Item, parts: Sequence[Part], positions: Sequence[tuple[float, float]], layout: Layout,
                           at: str, first: int, values: Sequence[object]) -> None:  # fmt: skip
    """Copies of a body may overlap (they join), but two round ones just touching, their outlines tangent, meet along a
    line up their sides (at a point, round a ball's or a dome's foot), on which the part meets itself: a fuzz's six
    domes in a circle, each just touching the next, built with the face's own between them where the spec has none
    (V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-seventh part). Asked: apart, or overlapping."""
    discs = [p for p in parts if p.disc]
    for j in range(len(positions)):
        for i in range(j):
            for a in discs:
                for b in discs:
                    d = fs.hypot(a.centre[0] + positions[i][0] - b.centre[0] - positions[j][0],
                                 a.centre[1] + positions[i][1] - b.centre[1] - positions[j][1])  # fmt: skip
                    if d <= EPS or min(abs(d - a.half[0] - b.half[0]), abs(d - abs(a.half[0] - b.half[0]))) > 1e-6:
                        continue
                    layout.problem("question", at,
                                   f"copies {first + i + 1} and {first + j + 1} of {item.id} just touch, along a line "
                                   "where the part would meet itself: should they stand apart, or overlap?", values)  # fmt: skip
                    return


def _check_touching_apart(item: Item, parts: Sequence[Part], positions: Sequence[tuple[float, float]], layout: Layout,
                          at: str, first: int, values: Sequence[object]) -> None:  # fmt: skip
    """Copies of a cut or of what stands (a boss) that may not overlap, two round ones just touching, their outlines
    tangent: the material between them, or their sides, meet along a line where the part meets itself (a fuzz's two
    holes 2.5 across in a row 2.5 apart on each of five pegs' ends, built with a wall between them where the spec has
    none: V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-fourth part), as copies of a body just touching do
    (:func:`_check_touching_copies`). Asked: apart. Each disc held near the others by a grid as wide as two of the
    widest, so thousands of copies take no longer than their overlaps' check."""
    discs = [p for p in parts if p.disc]
    if not discs or len(positions) < 2:
        return
    widest = max(p.half[0] for p in discs)
    cell = 2 * widest + 1e-3
    grid: dict[tuple[int, int], list[tuple[int, Part, float, float]]] = {}
    for n, (p1, p2) in enumerate(positions):
        for a in discs:
            x, y = a.centre[0] + p1, a.centre[1] + p2
            gx, gy = math.floor(x / cell), math.floor(y / cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for m, b, bx, by in grid.get((gx + dx, gy + dy), ()):
                        d = fs.hypot(x - bx, y - by)
                        if d <= EPS or min(abs(d - a.half[0] - b.half[0]), abs(d - abs(a.half[0] - b.half[0]))) > 1e-6:
                            continue
                        layout.problem("question", at,
                                       f"copies {first + m + 1} and {first + n + 1} of {item.id} just touch, along a "
                                       "line where the part would meet itself: should they stand apart?", values)  # fmt: skip
                        return
            grid.setdefault((gx, gy), []).append((n, a, x, y))


def _check_leaning_touching(item: Item, lean: Lean, face: FlatFace, positions: Sequence[tuple[float, float]],
                            layout: Layout, at: str, first: int, values: Sequence[object]) -> None:  # fmt: skip
    """Round copies leaning on a face, their sides just touching along a line (a fuzz's eight bosses leaning 24 degrees,
    0.317 mm across and 0.317 apart square to their lean: the part met itself where the two touch): asked about, as
    upright ones are (:func:`_check_touching_apart`). Leaning alike they are parallel, as far apart as their points are
    square to their axis."""
    discs = [p for p in SOLVE[item.kind].outline(item, layout, face.axes) if p.disc]
    if not discs:
        return
    order = sorted(range(len(positions)), key=lambda i: positions[i])
    widest = max(p.half[0] for p in discs)
    for k, j in enumerate(order):
        for i in reversed(order[:k]):
            dx, dy = positions[j][0] - positions[i][0], positions[j][1] - positions[i][1]
            if dx * lean.c > 2 * widest + 1e-3:
                break
            along = (dx * lean.way[0] + dy * lean.way[1]) * lean.s
            apart = math.sqrt(max(dx * dx + dy * dy - along * along, 0.0))
            if any(abs(apart - a.half[0] - b.half[0]) <= 1e-6 for a in discs for b in discs):
                one, other = sorted((i, j))
                layout.problem("question", at,
                               f"copies {first + one + 1} and {first + other + 1} of {item.id} just touch, along a line "
                               "where the part would meet itself: should they stand apart?", values)  # fmt: skip
                return


def _failing_axes(
    face: FlatFace, parts: Sequence[Part], p1: float, p2: float
) -> list[int]:
    """The axes of the face an outline runs past, for routing; both when it can't be said."""
    if face.shape != "rect":
        return [0, 1]
    b1, b2 = bbox(parts)
    found = [
        k
        for k, (p, b) in enumerate(((p1, b1), (p2, b2)))
        if abs(p) + b > face.half[k] + EPS
    ]
    return found or [0, 1]


def _measured_from(face: FlatFace) -> str:
    """Where a place on an outline's end is measured from, said where that isn't the outline's point (0, 0): a writer
    who drew a pivot there measured from it (the corpus's elbow-brace rails)."""
    if face.drawn_about is None:
        return ""
    c1, c2 = (round(c, 4) + 0.0 for c in face.drawn_about)
    if abs(c1) <= EPS and abs(c2) <= EPS:
        return ""
    return (f" (a place on an outline's end is measured from the middle of the box round the outline, at ({c1:g}, "
            f"{c2:g}) in the outline's own coordinates, not from its point (0, 0))")


def _check_fits(item: Item, face: FlatFace, positions: Sequence[tuple[float, float]], layout: Layout,
                at: str, first: int) -> None:  # fmt: skip
    """Every copy lies on the face; a body at least meets it.

    A body may overhang the face it stands on (a bolt's head on its shank) but
    must meet it; not a pocket's floor or a hollow's inside, whose edges are
    walls. A cut that fits nowhere on its face, and goes through, cuts
    the part apart: CAN'T. Anything else that doesn't fit is a question.
    """
    parts = _covered(item, layout, face)
    footing = _footing(item)
    if not parts and footing is None:
        return
    entry = SOLVE[item.kind]

    def blamed(axes_: Iterable[int], *, placed: bool) -> list[object]:
        values: list[object] = []
        for k in axes_:
            values += _item_values(item, *_outline_fields(item, face.axes, k))
            values += layout.values_of(face.axis_sources[k])
            if placed:
                values += _place_values(item, face.axes[k])
        return values

    if entry.body:
        # A pocket's floor, or a hollow's inside, has walls at its edges (revision 28, step 4's forty-eighth part): a
        # body standing on it overhangs none of them, or it would run into them (a block on a pocket's floor wider than
        # it filled the pocket, which the part then hadn't: a fuzz's); as high as they rise, where it is wider there
        # than at its foot (a cone wider at its top: its fifty-third part).
        rise = _walls(face)
        foot = footing if footing is not None else parts
        within = (entry.widest(item, layout, face.axes, rise) if rise > 0.0 else None) or foot
        bore = entry.bore_reach(item)
        for n, (p1, p2) in enumerate(positions):
            if not face.meets(foot, (p1, p2)) or (bore > 0.0 and _farthest_of(face, (p1, p2)) < bore - EPS):
                # Its bore over all the face (a tube wider than a cone's top it stands on: a fuzz's, built apart
                # from it: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-sixth part) meets it nowhere either.
                layout.problem("question", at,
                               f"{item.id} copy {first + n + 1} doesn't meet the {face.name} face it stands on"
                               + _measured_from(face), blamed([0, 1], placed=True))  # fmt: skip
                return
            if rise > 0.0 and not face.unopened().holds(within, (p1, p2)):  # (over the hole in it, no wall is)
                wider = "" if within is foot else f" as high as the wall rises ({rise:g} mm)"
                layout.problem("question", at,
                               f"{item.id} copy {first + n + 1} runs past the edge of face {face.name}{wider}, into "
                               "the wall round it" + _measured_from(face),
                               blamed([0, 1], placed=True) + ([*layout.values_of(face.depth_sources),
                                                               *_item_values(item, *entry.widens_by)]
                                                              if within is not foot else []))  # fmt: skip
                return
            if _against_a_wall(item, face, parts, (p1, p2), layout, at, first + n, blamed([0, 1], placed=True)):
                return
        return
    cut = entry.cut
    b1, b2 = bbox(centred(parts))
    fits = face.fits_somewhere(parts, cut=cut)
    if fits is False:
        severs = cut and _is_through(item)
        failing = [k for k, b in enumerate((b1, b2)) if b > face.half[k] + EPS] or [
            0,
            1,
        ]
        shown = (f"{2 * face.half[0]:g} x {2 * face.half[1]:g} mm" if face.shape == "rect"
                 else f"Ø{2 * face.half[0]:g} mm")  # fmt: skip
        layout.problem("cant" if severs else "question", at,
                       f"{item.id} ({2 * b1:g} x {2 * b2:g} mm) is larger than the face it is on "
                       f"({face.name}, {shown})" + (": cut through, it would cut the part apart" if severs else ""),
                       blamed(failing, placed=False) + ([item.get("depth")] if severs else []))  # fmt: skip
        return
    for n, (p1, p2) in enumerate(positions):
        if cut and face.in_its_hole(parts, (p1, p2)):
            layout.problem("question", at, f"{item.id} copy {first + n + 1} lies wholly in the hole in the "
                           f"middle of face {face.name}: it would cut nothing", blamed([0, 1], placed=True))  # fmt: skip
            return
        if not face.holds(parts, (p1, p2), cut=cut):
            into_hole = face.opening is not None and face.unopened().holds(parts, (p1, p2))
            where = f"breaks into the hole in the middle of face {face.name}" if into_hole else (
                f"runs past the edge of face {face.name}")  # fmt: skip
            layout.problem("question", at, f"{item.id} copy {first + n + 1} {where}" + _measured_from(face),
                           blamed(_failing_axes(face, parts, p1, p2), placed=True))  # fmt: skip
            return
        if cut and face.touches_its_edge(parts, (p1, p2)):
            layout.problem("question", at, f"{item.id} copy {first + n + 1} touches the edge of face {face.name}: "
                           "the wall between them would be nothing there" + _measured_from(face),
                           blamed([0, 1], placed=True))  # fmt: skip
            return
        if not cut and _against_a_wall(item, face, parts, (p1, p2), layout, at, first + n, blamed([0, 1], placed=True)):
            return


def _farthest_of(face: FlatFace, at_: tuple[float, float]) -> float:
    """How far the face's farthest point is from ``at_`` (in its axes, about its centre)."""
    if face.shape in ("disc", "annulus"):
        return fs.hypot(*at_) + face.half[0]
    if face.shape == "rect":
        return max(fs.hypot(s1 * face.half[0] - at_[0], s2 * face.half[1] - at_[1]) for s1 in (-1, 1) for s2 in (-1, 1))
    assert face.profile is not None
    return max(fs.hypot(q.at(k / 16)[0] - at_[0], q.at(k / 16)[1] - at_[1]) for q in face.profile.pieces
               for k in range(17))  # fmt: skip


def _walls(face: FlatFace) -> float:
    """How high walls rise round a face's edges, which what stands on it lies within (frame.md): a pocket's floor's,
    its depth; a hollow's inside's, across the hollow (to its open side, if it has one); 0 for none."""
    return face.walls if face.walls > 0.0 or face.less is None else face.less.depth


def _against_a_wall(item: Item, face: FlatFace, parts: Sequence[Part], at_: tuple[float, float], layout: Layout,
                    at: str, n: int, values: list[object]) -> bool:  # fmt: skip
    """Something round standing on a face at whose edge a wall rises (a hollow's inside; a pocket's floor: V2-stage4b-0c.md
    3.5, revision 28, step 4's fifty-third part), touching that edge from within: it would lie against the wall along a
    line, on which the part meets itself (a boss in a box's corner, its side just touching the two walls). Asked how
    far clear of it (it can't run into the wall: off its face). A flat side flush with the wall joins it, and so does
    a round one as wide as a round face, rising square from its foot along its wall (a rod in a round pocket as wide);
    one leaving the wall at its foot (a ball's, a cone's) touches it all round (a fuzz's ball as wide as the round
    pocket it stands in, built with the wall's foot where the spec has none)."""
    if _walls(face) <= 0.0 or not parts:
        return False
    first = parts[0]
    all_round = (face.shape == "disc" and len(parts) == 1 and first.disc and abs(first.half[0] - face.half[0]) <= EPS
                 and fs.hypot(first.centre[0] + at_[0], first.centre[1] + at_[1]) < EPS
                 and not SOLVE[item.kind].rises_square(item))  # fmt: skip
    if not all_round and not face.unopened().touches_its_edge(parts, at_):
        return False
    layout.problem("question", at,
                   f"{item.id} copy {n + 1} touches the wall at the edge of face {face.name} along a line"
                   + (" all round it" if all_round else "") + ", where the part would meet itself: "
                   + ("should it be smaller, or the face wider?" if all_round else
                      "how far clear of the wall should it stand?"), values)  # fmt: skip
    return True


def _against_its_foot(item: Item, face: FlatFace, host: tuple[str, int, str], positions: Sequence[tuple[float, float]],
                      layout: Layout, at: str, first: int) -> None:  # fmt: skip
    """Something round standing on a side of what stands on a face (a block on a rod's end), touching that side's edge
    along its foot from within, where the face below runs on past the side: it would lie against that face along a
    line, on which the part meets itself, as against a hollow's wall (:func:`_against_a_wall`; a fuzz's rod as thick
    as the block whose side it stood on was high, its side along the rod's end the block stood on, built with that
    end's face where the spec has none: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-sixth part). Asked how far
    clear of it. A flat side flush with it joins it."""
    entry = SOLVE[item.kind]
    stands = layout.instances.get(host[0], [])
    owner = stands[host[1]] if host[1] < len(stands) else None
    if not entry.solid or entry.cut or owner is None or owner.host is None or owner.local is not None \
            or owner.direction is not None or face.local is not None:  # fmt: skip
        return
    below = layout.faces.get(owner.host[:2], {}).get(owner.host[2])
    if not isinstance(below, FlatFace) or below.local is not None:
        return
    ways = [sum(w[k] * owner.normal[k] for k in range(3)) for w in (face.frame.u, face.frame.v)]
    j = next((m for m in (0, 1) if abs(abs(ways[m]) - 1.0) <= EPS), None)
    if j is None:
        return
    foot = -face.half[j] if ways[j] > 0.0 else face.half[j]  # its edge along the face below, along j
    parts = [q for q in _covered(item, layout, face) if q.disc]
    for n, (p1, p2) in enumerate(positions):
        for part in parts:
            centre = (part.centre[0] + p1, part.centre[1] + p2)
            if abs(abs(centre[j] - foot) - part.half[0]) > EPS or (centre[j] - foot) * foot > 0.0:
                continue  # not touching that edge from within
            touch = [centre[0], centre[1]]
            touch[j] = foot
            probe = face.frame.at(touch[0], touch[1], 10 * EPS)  # just out from the side, on the face below
            if not below.holds((disc(EPS),), below.frame.on(probe)):
                continue  # the face below doesn't run on past the side there
            values = [*_item_values(item, *_outline_fields(item, face.axes, j)), *_place_values(item, face.axes[j]),
                      *layout.values_of(face.axis_sources[j])]  # fmt: skip
            layout.problem("question", at,
                           f"{item.id} copy {first + n + 1} touches the edge of face {face.name} of {host[0]} along its "
                           f"foot, where {owner.host[0]}'s {owner.host[2]} face runs on past it: it would lie against "
                           "that face along a line, where the part would meet itself. How far clear of it should it "
                           "stand?", values)  # fmt: skip
            return


def _check_severs(item: Item, face: FlatFace, host: tuple[str, int, str], parts: Sequence[Part],
                  positions: Sequence[tuple[float, float]], layout: Layout, at: str, first: int,
                  resolved: float | None = None) -> None:  # fmt: skip
    """A cut right across a body's face, and through it, cuts the part in two: CAN'T.

    Right across means from one edge of the face to the other, with material
    left on both sides of it. Settled only where nothing else could hold the
    two pieces together: the host is a solid body on its own, standing on
    nothing, with nothing on it. A shelled body is left out: through its
    wall, a cut only opens it.

    At an end, the same cut takes the body's end away: the body is only
    shorter, its end face gone, and the length it was given is nowhere on the
    part (a bar's notch right across its end and through it was accepted,
    built, and held: neither the bar's length nor the notch's was there to
    measure). Asked about: a shorter body, or some of its end left?
    """
    owner = layout.items.get(host[0])
    if face.shape != "rect" or owner is None:
        return
    if any(SOLVE[other.kind].hollows and other.get("of") == owner.id for other in layout.items.values()):
        return
    if _severs_standing(item, face, host, parts, positions, layout, at, first, resolved) or not SOLVE[owner.kind].body:
        return
    alone = owner.get("on") is None and not any(
        isinstance(on := other.get("on"), On) and on.item == owner.id and SOLVE[other.kind].solid
        for other in layout.items.values()
    )  # fmt: skip
    end = end_of(item)
    far = reach(parts)
    for n, (p1, p2) in enumerate(positions):
        nearest = max(fs.hypot(p1, p2) - far, 0.0)
        deep = mm(end.depth) if isinstance(end, Blind) else resolved
        if not (
            isinstance(end, (ThroughAll, ThroughEverything))
            or (deep is not None and deep >= face.material_under((disc(0.0),), (nearest, 0.0)) - EPS)
        ):
            continue
        for part in parts:
            if part.disc:
                continue
            centre = (part.centre[0] + p1, part.centre[1] + p2)
            for k in (0, 1):
                j = 1 - k
                across = (centre[k] - part.half[k] <= -face.half[k] + EPS
                          and centre[k] + part.half[k] >= face.half[k] - EPS)  # fmt: skip
                between = (centre[j] - part.half[j] > -face.half[j] + EPS
                           and centre[j] + part.half[j] < face.half[j] - EPS)  # fmt: skip
                if not across or (between and not alone):
                    continue
                # Where it is across the cut decides it, centred included: in
                # the middle is the worst place there is, not the best.
                place = _place_of(item)
                where = place.axes.get(face.axes[j]) if place is not None else None
                values = [where, *_item_values(item, *_outline_fields(item, face.axes, k)), *_place_values(item, face.axes[j]),
                          *layout.values_of(face.axis_sources[k]), item.get("depth")]  # fmt: skip
                if between:
                    layout.problem("cant", at,
                                   f"{item.id} copy {first + n + 1} goes right across face {face.name} and through "
                                   "it: it would cut the part in two", values)  # fmt: skip
                else:
                    layout.problem("question", at,
                                   f"{item.id} copy {first + n + 1} goes right across face {face.name} at its end, "
                                   f"and through it: it would take that end of {owner.id} away, leaving {owner.id} "
                                   f"only shorter. Should {owner.id} be shorter instead, or some of its end be left?",
                                   values)  # fmt: skip
                return


def _severs_standing(item: Item, face: FlatFace, host: tuple[str, int, str], parts: Sequence[Part],
                     positions: Sequence[tuple[float, float]], layout: Layout, at: str, first: int,
                     resolved: float | None) -> bool:  # fmt: skip
    """A cut right across a side of what stands on a face (a post, a rib, a block on a block), square to the way it
    stands, and through it: what is beyond the cut, out to its far end, is held by nothing, where nothing stands on it
    (a fuzz's slot across a post's side and through it, built in two solids: V2-stage4b-0c.md 3.5, revision 28, step
    4's fifty-fifth part). The part in two, CAN'T, at its foot too (cut off what it stands on); at its far end, that
    end taken away, leaving it only shorter: asked about, as at a body's end (:func:`_check_severs`). Round the way it
    stands (a slit up its height), each side still stands on its foot. True where it is said."""
    owner = layout.items[host[0]]
    stands = layout.instances.get(owner.id, [])
    inst = stands[host[1]] if host[1] < len(stands) else None
    if (not isinstance(owner.get("on"), On) or inst is None or inst.direction is not None or inst.local is not None
            or face.local is not None):  # fmt: skip
        return False
    faces = layout.faces.get(host[:2], {})
    for other in layout.items.values():
        on = other.get("on")
        if not (isinstance(on, On) and on.item == owner.id and SOLVE[other.kind].solid):
            continue
        # What stands on it may hold what is beyond the cut: a body, which may meet other things, or what stands on
        # a side, across the cut. A standing feature on its far end is held by it alone.
        there = faces.get(on.face)
        if SOLVE[other.kind].body or not isinstance(there, FlatFace) or there.local is not None or abs(
                sum(there.frame.n[i] * inst.normal[i] for i in range(3)) - 1.0) > EPS:  # fmt: skip
            return False
    # Along which of the face's axes it stands, and which way: its foot at that axis's low end, or its high.
    ways = [sum(way[i] * inst.normal[i] for i in range(3)) for way in (face.frame.u, face.frame.v)]
    j = next((m for m in (0, 1) if abs(abs(ways[m]) - 1.0) <= EPS), None)
    if j is None:
        return False
    k = 1 - j
    foot = -1.0 if ways[j] > 0.0 else 1.0
    end = end_of(item)
    far = reach(parts)
    for n, (p1, p2) in enumerate(positions):
        nearest = max(fs.hypot(p1, p2) - far, 0.0)
        deep = mm(end.depth) if isinstance(end, Blind) else resolved
        if not (isinstance(end, (ThroughAll, ThroughEverything))
                or (deep is not None and deep >= face.material_under((disc(0.0),), (nearest, 0.0)) - EPS)):  # fmt: skip
            continue
        for part in parts:
            if part.disc:
                continue
            centre = (part.centre[0] + p1, part.centre[1] + p2)
            across = (centre[k] - part.half[k] <= -face.half[k] + EPS
                      and centre[k] + part.half[k] >= face.half[k] - EPS)  # fmt: skip
            low = centre[j] - part.half[j] <= -face.half[j] + EPS
            high = centre[j] + part.half[j] >= face.half[j] - EPS
            if not across or (low and high):
                continue
            at_foot, at_far = (low, high) if foot < 0 else (high, low)
            place = _place_of(item)
            where = place.axes.get(face.axes[j]) if place is not None else None
            values = [where, *_item_values(item, *_outline_fields(item, face.axes, k)),
                      *_place_values(item, face.axes[j]), *layout.values_of(face.axis_sources[k]),
                      item.get("depth")]  # fmt: skip
            if at_far:
                layout.problem("question", at,
                               f"{item.id} copy {first + n + 1} goes right across face {face.name} of {owner.id} at "
                               f"its far end, and through it: it would take that end of {owner.id} away, leaving it "
                               f"only shorter. Should {owner.id} be shorter instead, or some of its end be left?",
                               values)  # fmt: skip
            else:
                layout.problem("cant", at,
                               f"{item.id} copy {first + n + 1} goes right across face {face.name} of {owner.id}, "
                               f"{'at its foot' if at_foot else 'square to the way it stands'}, and through it: it "
                               "would cut the part in two", values)  # fmt: skip
            return True
    return False


def _concentric_positions(item: Item, place: Place, face: FlatFace, host: tuple[str, int, str],
                          host_count: int, layout: Layout, at: str) -> list[tuple[float, float]] | None:  # fmt: skip
    """Where a concentric item goes: on the axis of its partner, projected onto the face."""
    here = at + pointer("place", "concentric")
    if place.axes or place.pattern:
        layout.issue("fault", at + pointer("place"),
                     "concentric fixes the position; give no axes or pattern with it")  # fmt: skip
        return None
    partner_id = place.concentric
    assert partner_id is not None
    if partner_id in layout.unplaced:
        return None
    others = layout.instances.get(partner_id)
    if not others:
        layout.issue("fault", here, f"no placed item {partner_id!r}")
        return None
    if partner_id == host[0]:
        partners = [others[host[1]]]
    elif host_count == 1 or len(others) == 1:
        partners = others  # every copy of the partner on the one host, or the one partner on each
    elif len(others) == host_count:
        partners = [others[host[1]]]
    else:
        layout.issue("fault", here,
                     f"{partner_id} has {len(others)} copies and {host[0]} {host_count}: say which goes with which")  # fmt: skip
        return None
    normal = face.frame.n
    # On a turned item's face (V2-stage4b-0c.md 3.5, revision 26, item 4): placed on as that face upright, so the
    # partner's axis is seen where it would be with it upright too, moved back by the face's motion.
    back = layout.motion.inverse() if layout.motion is not None else None
    positions = []
    for other in partners:
        origin, axis = other.origin, other.normal
        if back is not None:
            origin, axis = back.point(origin), back.vector(axis)
        if (
            abs(abs(sum(a * b for a, b in zip(axis, normal, strict=True))) - 1)
            > 1e-9
        ):
            layout.issue("fault", here,
                         f"{partner_id}'s axis doesn't run through face {face.name}: it can't be concentric there")  # fmt: skip
            return None
        positions.append(face.frame.on(origin))
    return positions


@dataclass(frozen=True)
class _Copy:
    instance: Instance
    material: float  # under the copy's footprint, at its thinnest; 0 where it overhangs
    depth_sources: tuple[Source, ...] = ()
    room: float = math.inf
    room_sources: tuple[Source, ...] = ()
    #: A copy standing round a side at an angle that isn't a frame axis's (item 3b's first step): placed as at the
    #: frame axis at or below its angle, and this turn about the side's axis by the rest takes it where it is.
    motion: Rigid | None = None


def _flat_instances(item: Item, face: FlatFace, host: tuple[str, int, str], host_count: int,
                    layout: Layout, at: str, first: int) -> list[_Copy]:  # fmt: skip
    place = _place_of(item)
    a1, a2 = face.axes
    for name in ("along", "thickness_along"):
        axis = _choice_of(item, name)
        if axis is not None and axis not in face.axes:
            layout.issue("fault", at + pointer(name),
                         f"{name} is {axis}, which doesn't lie in face {face.name}; it has {a1} and {a2}")  # fmt: skip
            return []
    if place is not None and place.angle is not None:
        layout.issue("fault", at + pointer("place", "angle"),
                     "an angle places an item round a round side; on a flat face, place it along the face's axes")  # fmt: skip
        return []
    if (face.turn != 0.0 and not _turns(item, layout, face.axes) and not _round(item, layout, face)
            and SOLVE[item.kind].shape(item, layout, face.axes) is None):  # fmt: skip
        layout.issue("unable", at + pointer("on", "face"),
                     f"face {face.name} of {host[0]} is turned with it, and so is what is placed on it: Forge turns a "
                     f"{item.kind} in a later step")  # fmt: skip
        return []
    placeable, resolved = _end_depth(item, face, layout, at) if SOLVE[item.kind].cut else (True, None)
    if not placeable:
        return []
    if ((place is not None and place.turn is not None) or leaning(item)
            or SOLVE[item.kind].shape(item, layout, face.axes) is not None):  # fmt: skip
        # Turned, leaning, or an outline of lines of its own (a hexagonal pocket): placed by that outline.
        return _turned_copies(item, place, face, host, layout, at, first, resolved)
    if place is not None and place.concentric:
        found = _concentric_positions(item, place, face, host, host_count, layout, at)
    else:
        found = _face_position(place, face, item, layout, at)
    if found is None:
        return []
    positions = found
    _check_fits(item, face, positions, layout, at, first)
    _against_its_foot(item, face, host, positions, layout, at, first)
    parts = _covered(item, layout, face)
    entry = SOLVE[item.kind]
    if (
        entry.cut and not entry.lettered
    ):  # letters, cut in or standing out, never cut through
        _check_severs(item, face, host, parts, positions, layout, at, first, resolved)
    values = [*_item_values(item, *_outline_fields(item)), *_place_values(item)]
    if not entry.body:
        _check_overlaps(item, parts, positions, layout, at, first, values)
    else:
        _check_touching_copies(item, parts, positions, layout, at, first, values)
    normal = face.frame.n
    footing = _footing(item)
    footprint: Footprint = footing if footing is not None else parts
    out = []
    for p1, p2 in positions:
        instance = Instance(
            item.id, 0, face.frame_at((p1, p2)).origin, normal, host, face.part_axes, depth=resolved
        )
        material = face.material_under(footprint, (p1, p2))
        out.append(
            _Copy(instance, material, face.depth_sources, face.room, face.room_sources)
        )
    if entry.cut and out:
        _check_depth(item, parts,
                     lambda mouth: min(face.material_under(mouth, (p1, p2)) for p1, p2 in positions),
                     layout, at, face.depth_sources, resolved, _most_of_flat(face, positions),
                     beyond=_standing_beyond(item, face, host, [o.instance for o in out], layout))  # fmt: skip
    return out


def _turns(item: Item, layout: Layout, axes: tuple[str, str]) -> bool:
    """Whether a turn turns an item in its face's plane: as a rounded rectangle (a box, a slot, a pocket), or as an
    outline of its own that it is placed by only turned (an extrusion's: V2-stage4b-0c.md 3.5, revision 26, item 7)."""
    entry = SOLVE[item.kind]
    return entry.turnable(item, layout, axes) is not None or entry.turned_shape(item, layout, axes) is not None


def _round(item: Item, layout: Layout, face: FlatFace) -> bool:
    """Whether an item's outline on a face is round about its point, the same however it is turned: a revolution
    standing on it is, turned about the line out of the face through its point (V2-stage4b-0c.md 3.5, revision 26,
    item 7); an extrusion isn't."""
    entry = SOLVE[item.kind]
    if entry.profiled:
        return entry.spun
    parts = entry.outline(item, layout, face.axes)
    return bool(parts) and all(p.disc and p.centre == (0.0, 0.0) for p in parts)


# ----------------------------------------------------------------------
# Turned in the face's plane (V2-stage4b-0c.md, 3.3, 1b's first move)
# ----------------------------------------------------------------------
def turned_outline(item: Item, layout: Layout, axes: tuple[str, str]) -> Shape | None:
    """An item's outline on a flat face, turned by its ``place.turn``, about its point; leaning (``tilt``), its section
    by the face's plane (:mod:`forge_spec.lean`); an outline of lines its parts can't make (a hexagonal pocket's:
    SolveKind.shape), as it is or turned; None if it neither turns nor leans and its outline is its parts."""
    lean = lean_of(item, axes) if leaning(item) else None
    if lean is not None:
        return _leaning_outline(item, layout, axes, lean)
    place = _place_of(item)
    own = SOLVE[item.kind].shape(item, layout, axes)
    if own is not None:
        return own if place is None or place.turn is None else own.turned(*_turn(degrees(place.turn)))
    if place is None or place.turn is None:
        return None
    swept = SOLVE[item.kind].turned_shape(item, layout, axes)
    if swept is not None:  # an extrusion's outline, about its point
        return swept.turned(*_turn(degrees(place.turn)))
    sizes = SOLVE[item.kind].turnable(item, layout, axes)
    if sizes is None:
        return None
    h1, h2, r = sizes
    return Shape.rect((0.0, 0.0), (h1, h2), (r, r, r, r)).turned(
        *_turn(degrees(place.turn))
    )


def _leaning_outline(item: Item, layout: Layout, axes: tuple[str, str], lean: Lean) -> Shape | None:
    """A leaning item's foot on its face: its cross-section drawn out along its lean by 1 / cos(tilt), turned with it
    (a post's rectangle), or the polygon round the ellipse its circle draws (a hole's widest, a boss's)."""
    sizes = SOLVE[item.kind].turnable(item, layout, axes)
    if sizes is not None:  # a post: its own half sizes along the face's axes, before it is turned
        h1, h2, r = sizes
        h1, h2 = (h1 * lean.stretch, h2) if lean.along_first else (h1, h2 * lean.stretch)
        place = _place_of(item)
        turn = _turn(degrees(place.turn)) if place is not None and place.turn is not None else (1.0, 0.0)
        return Shape.rect((0.0, 0.0), (h1, h2), (r, r, r, r)).turned(*turn)
    parts = SOLVE[item.kind].outline(item, layout, axes)
    if len(parts) != 1 or not parts[0].disc or parts[0].half[0] <= 0.0:
        return None
    r = parts[0].half[0]
    return ellipse(r * lean.stretch, r, lean.way)


def _leaning_faults(item: Item, face: FlatFace, layout: Layout, at: str) -> Lean | None:
    """A leaning item's lean on its face, or None and why not: its way not one of the face's axes, its tilt out of
    range, or a countersink (a later step). On a face without the same material under all of it, the material along
    its lean is each copy's (:func:`_leaning_over`)."""
    tilt, towards = item.get("tilt"), item.get("tilt_towards")
    if not isinstance(towards, Choice):
        layout.issue("fault", at + pointer("tilt"), "a tilt says which way it leans: give its tilt_towards")
        return None
    if towards.value[1] not in face.axes:
        layout.issue("fault", at + pointer("tilt_towards"),
                     f"it leans towards {towards.value}, which isn't one of face {face.name}'s axes {face.axes}")  # fmt: skip
        return None
    assert isinstance(tilt, Value)
    t = degrees(tilt)
    if not 0.0 < t < 90.0:
        layout.issue("fault", at + pointer("tilt"), f"a tilt is more than 0 and less than 90 degrees, not {t:g}")
        return None
    if t > MOST + EPS:
        layout.issue("unable", at + pointer("tilt"), f"Forge leans an item at most {MOST:g} degrees, for now")
        return None
    if isinstance(item.get("countersink"), Countersink):
        layout.issue("unable", at + pointer("countersink"), "Forge leans a plain or counterbored hole; a "
                     "countersunk one leaning is a later step")  # fmt: skip
        return None
    return lean_of(item, face.axes)


def _axis_vec(axis: str) -> Vec:
    k = _INDEX[axis]
    return (1.0 if k == 0 else 0.0, 1.0 if k == 1 else 0.0, 1.0 if k == 2 else 0.0)


def _turned_copies(item: Item, place: Place | None, face: FlatFace, host: tuple[str, int, str], layout: Layout,
                   at: str, first: int, resolved: float | None = None) -> list[_Copy]:  # fmt: skip
    """The copies of an item turned in the face's plane, or leaning on it: placed, fitted to the face, held apart and
    its depth checked on its outline turned, or its section by the face (forge_spec.lean)."""
    lean = None
    if leaning(item):
        lean = _leaning_faults(item, face, layout, at)
        if lean is None:
            return []
    here = at + pointer("place", "turn")
    if (lean is None and not _turns(item, layout, face.axes)
            and SOLVE[item.kind].shape(item, layout, face.axes) is None):  # fmt: skip
        parts = SOLVE[item.kind].outline(item, layout, face.axes)
        what = f"a {item.kind}" + (" with a round outline" if len(parts) == 1 and parts[0].disc else "")
        layout.issue("fault", here,
                     f"Forge turns a slot, a pocket that isn't round, a rib, a tab, a block, a post, an extrusion or a line of letters in a face's plane, not {what}")  # fmt: skip
        return []
    if place is not None and place.concentric:
        layout.issue(
            "fault",
            here if lean is None else at + pointer("tilt"),
            "a turned or leaning item is placed along the face's axes, not concentric with another",
        )
        return []
    shape = turned_outline(item, layout, face.axes)
    assert shape is not None
    # Placed by its turned outline (a line of letters by its line's box); fitted, held apart and its depth held
    # on what it covers turned with it (letters, their ink's box: text.md).
    positions = _face_position(place, face, item, layout, at, shape)
    if positions is None:
        return []
    entry = SOLVE[item.kind]
    covered = (_turned_covers(item, layout, face, place) if place is not None else None) or shape
    turn = degrees(place.turn) if place is not None and place.turn is not None else 0.0
    values = [
        *_item_values(item, *_outline_fields(item)),
        *_place_values(item),
        *([place.turn] if place is not None and place.turn is not None else []),
        *([item.get("tilt"), item.get("tilt_towards")] if lean is not None else []),
    ]
    how = (f"turned {turn:g}\u00b0" if lean is None
           else f"leaning {lean.tilt:g}\u00b0" + (f" and turned {turn:g}\u00b0" if turn else ""))  # fmt: skip
    if lean is None and (place is None or place.turn is None):  # an outline of its own, not turned (a hexagon)
        how = ""
    for n, (p1, p2) in enumerate(positions):
        if entry.cut and face.in_its_hole(covered, (p1, p2)):
            layout.problem("question", at,
                           f"{item.id} copy {first + n + 1}" + (f", {how}," if how else "") + " lies wholly in the hole in "
                           f"the middle of face {face.name}: it would cut nothing", [*values, *layout.values_of(face.sources)])  # fmt: skip
            return []
        if not face.holds(covered, (p1, p2), cut=entry.cut and lean is None):
            severs = entry.cut and _is_through(item)
            layout.problem("question", at,
                           f"{item.id} copy {first + n + 1}" + (f", {how}," if how else "") + f" runs off face {face.name}"
                           + (": cut through, it could cut the part apart" if severs else ""),
                           [*values, *layout.values_of(face.sources)])  # fmt: skip
            return []
    if not entry.body:
        pair = turned_copies_overlap(covered, positions)
        if pair is not None:
            i, j = pair
            layout.problem(
                "question",
                at,
                f"copies {first + i + 1} and {first + j + 1} of {item.id} overlap",
                values,
            )
    if lean is not None:
        _check_leaning_touching(item, lean, face, positions, layout, at, first, values)
        if entry.solid and not _leaning_within(item, lean, face, shape, positions, layout, at, first, values):
            return []
        return _leaning_copies(item, lean, face, host, layout, at, first, positions, values)
    out = []
    for p1, p2 in positions:
        instance = Instance(
            item.id, 0, face.frame_at((p1, p2)).origin, face.frame.n, host, face.part_axes, depth=resolved
        )
        material = face.material_under(covered, (p1, p2))
        out.append(
            _Copy(instance, material, face.depth_sources, face.room, face.room_sources)
        )
    if entry.cut and out:
        _check_depth(item, (), lambda _mouth: min(face.material_under(covered, (p1, p2)) for p1, p2 in positions),
                     layout, at, face.depth_sources, resolved, _most_of_flat(face, positions, covered),
                     beyond=_standing_beyond(item, face, host, [o.instance for o in out], layout))  # fmt: skip
    return out


def _leaning_within(item: Item, lean: Lean, face: FlatFace, foot: Shape, positions: Sequence[tuple[float, float]],
                    layout: Layout, at: str, first: int, values: list[object]) -> bool:  # fmt: skip
    """A leaning body on a face with walls round it (a pocket's floor, a hollow's inside) lies within them as high as
    they rise (frame.md; V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-third part): its section by the face drawn
    along its lean as far as that goes up to there, or up to its axis's end where that is lower (a little more than
    all it covers near its top: what leans is as wide all along it). Asked about where it doesn't."""
    rise = _walls(face)
    if rise <= 0.0:
        return True
    entry = SOLVE[item.kind]
    height = entry.height(item)
    up = min(rise, height[0] * lean.c) if height is not None else rise
    swept = foot.swept(up * lean.tan * lean.way[0], up * lean.tan * lean.way[1])
    for n, (p1, p2) in enumerate(positions):
        if not face.unopened().holds(swept, (p1, p2)):
            layout.problem("question", at,
                           f"{item.id} copy {first + n + 1}, leaning {lean.tilt:g}\u00b0, runs into the wall round face "
                           f"{face.name} as high as the wall rises ({rise:g} mm)" + _measured_from(face),
                           [*values, *_item_values(item, *entry.rises_by),
                            *layout.values_of(face.sources), *layout.values_of(face.depth_sources)])  # fmt: skip
            return False
    return True


def _leaning_copies(item: Item, lean: Lean, face: FlatFace, host: tuple[str, int, str], layout: Layout, at: str,
                    first: int, positions: Sequence[tuple[float, float]], values: list[object]) -> list[_Copy]:  # fmt: skip
    """A leaning item's copies, placed on a face with the same material under all of it, ``T`` thick: each with its
    direction, the material along its axis that a blind cut of its radius stays in, ``(T - r sin) / cos``; a cut's
    depths held to that; what stands reaching back into the face from its foot by its half size along its lean times
    tan(tilt), which the face must have under it (forge_spec.lean)."""
    if not face.uniform:
        return _leaning_over(item, lean, face, host, layout, at, positions, values)
    entry = SOLVE[item.kind]
    thick = face.depth_below
    direction = lean.direction(face.frame.n, face.frame.u, face.frame.v)

    def along(radius: float) -> float:
        return (thick - radius * lean.s) / lean.c

    if entry.cut:
        hole = layout.diameters.get(item.id, 0.0) / 2
        material = along(hole)
        # Its floor, square to its axis, comes down to the far side first at its lowest edge.
        _check_depth(item, (), lambda mouth: along(max(p.half[0] for p in mouth) if mouth else hole),
                     layout, at, face.depth_sources,
                     most_of=lambda mouth: along(-max(p.half[0] for p in mouth) if mouth else -hole))  # fmt: skip
    else:
        sizes = entry.turnable(item, layout, face.axes)
        if sizes is not None:
            half = sizes[0] if lean.along_first else sizes[1]
        else:
            parts = entry.outline(item, layout, face.axes)
            half = parts[0].half[0] if parts else 0.0
        reach = half * lean.tan
        material = thick
        if reach > thick - EPS:
            layout.problem("question", at,
                           f"{item.id}, leaning {lean.tilt:g}\u00b0, reaches {reach:g} mm back into face {face.name} "
                           f"from its foot, which has {thick:g} mm of material under it",
                           [*values, *layout.values_of(face.depth_sources)])  # fmt: skip
            return []
    out = []
    for p1, p2 in positions:
        instance = Instance(item.id, 0, face.frame_at((p1, p2)).origin, face.frame.n, host, face.part_axes,
                            direction=direction)  # fmt: skip
        out.append(_Copy(instance, material, face.depth_sources, face.room, face.room_sources))
    return out


def _leaning_over(item: Item, lean: Lean, face: FlatFace, host: tuple[str, int, str], layout: Layout, at: str,
                  positions: Sequence[tuple[float, float]], values: list[object]) -> list[_Copy]:  # fmt: skip
    """A leaning item's copies on a face without the same material under all of it (V2-stage4b-0c.md 3.5, revision
    25): each its own material along its lean, from where it is on the face (forge_spec.lean). A blind cut's depths
    held to the least of its copies'; one right through as far along its axis as its whole circle is past the
    material, where that is the same under all it crosses (the copy's ``depth``; else UNABLE, for now); what stands
    reaching back into the face from its foot held to the least material under its foot."""
    entry = SOLVE[item.kind]
    direction = lean.direction(face.frame.n, face.frame.u, face.frame.v)
    depths: list[float | None] = [None] * len(positions)
    if entry.cut:
        hole = layout.diameters.get(item.id, 0.0) / 2
        if _is_through(item):
            for k, place in enumerate(positions):
                depths[k] = through_in(face, place, lean, hole)
                if depths[k] is None:
                    layout.issue("unable", at + pointer("depth"),
                                 f"{item.id} copy {k + 1}, leaning, would come out on more than one far face, or into a "
                                 "hollow and on: Forge cuts a leaning cut right through where the material under all "
                                 "it crosses is the same, for now")  # fmt: skip
                    return []
        materials = [along_in(face, place, lean, hole) for place in positions]

        def material_of(mouth: tuple[Part, ...]) -> float:
            radius = max(p.half[0] for p in mouth) if mouth else hole
            return min(along_in(face, place, lean, radius) for place in positions)

        _check_depth(item, (), material_of, layout, at, face.depth_sources)
    else:
        sizes = entry.turnable(item, layout, face.axes)
        if sizes is not None:
            half, other = (sizes[0], sizes[1]) if lean.along_first else (sizes[1], sizes[0])
        else:
            parts = entry.outline(item, layout, face.axes)
            half = other = parts[0].half[0] if parts else 0.0
        reach = half * lean.tan
        foot = Shape.rect((0.0, 0.0), (half / lean.c, other)).turned(*lean.way)
        materials = [face.material_under(foot, place) for place in positions]
        for k, material in enumerate(materials):
            if reach > material - EPS:
                layout.problem("question", at,
                               f"{item.id} copy {k + 1}, leaning {lean.tilt:g}\u00b0, reaches {reach:g} mm back into face "
                               f"{face.name} from its foot, which has {material:g} mm of material under it there",
                               [*values, *layout.values_of(face.depth_sources)])  # fmt: skip
                return []
    out = []
    for (p1, p2), material, depth in zip(positions, materials, depths, strict=True):
        instance = Instance(item.id, 0, face.frame_at((p1, p2)).origin, face.frame.n, host, face.part_axes,
                            direction=direction, depth=depth)  # fmt: skip
        out.append(_Copy(instance, material, face.depth_sources, face.room, face.room_sources))
    return out


def _turned_covers(item: Item, layout: Layout, face: FlatFace, place: Place) -> Shape | None:
    """What a line of letters covers turned with it: its ink's box (off its line's middle where a letter's tail or
    hook reaches past the line), turned about its point; None for anything else, which covers its outline."""
    if not SOLVE[item.kind].lettered or place.turn is None:
        return None
    parts = _covered(item, layout, face)
    if not parts:
        return None
    (ink,) = parts
    return Shape.rect(ink.centre, ink.half).turned(*_turn(degrees(place.turn)))


def turned_copies_overlap(
    shape: Shape, positions: Sequence[tuple[float, float]]
) -> tuple[int, int] | None:
    """The first two copies of a turned outline, at these positions, whose insides meet, or None (touching is apart)."""
    if len(positions) < 2:
        return None
    (l1, l2), (h1, h2) = shape.box()

    def close(j: int, i: int) -> bool:
        return shapes_overlap(shape.moved(*positions[j]), shape.moved(*positions[i]))

    return first_close_pair(positions, range(len(positions)), (h1 - l1, h2 - l2), close)


def _leaning_thread(item: Item, of: str, layout: Layout, at: str) -> None:
    """A thread on a leaning rod (step 5.4): along its lean from its far end, clear of its foot: the rod's side meets
    the face's plane up to its radius times the tangent of its lean from its point, so a thread longer than the rest
    of it is a CAN'T."""
    rod = layout.items[of]
    for copy in layout.instances.get(of, []):
        if copy.direction is None:
            continue
        c = sum(copy.direction[k] * copy.normal[k] for k in range(3))
        s = math.sqrt(max(1.0 - c * c, 0.0))
        rises = SOLVE[rod.kind].height(rod)
        diameter = rod.get("diameter")
        if rises is None or not isinstance(diameter, Value):
            return
        clear = rises[0] - mm(diameter) / 2 * s / c
        long = item.get("length")
        threaded = mm(long) if isinstance(long, Value) else rises[0]
        if threaded > clear - EPS:
            layout.issue("unable", at + pointer("length" if isinstance(long, Value) else "of"),
                         f"{of} leans on its face: a thread on it runs from its far end, clear of its foot, at most "
                         f"{clear:.3g} mm along it; this one is {threaded:g} mm")  # fmt: skip
            return


def _check_turned_edges(
    spec: PartSpec, layout: Layout, position: Mapping[str, int]
) -> None:
    """A rounding or chamfer of a leaning item's edges is a later move; so is a thread on a leaning rod. A turned
    item's edges, and those of what is on a turned item's faces, are rounded as with it upright (edges.md)."""
    for item in spec.items:
        of = item.get("of")
        edges = item.get("edges")
        acted_on = edges.of if isinstance(edges, EdgeSet) else of if SOLVE[item.kind].threads else None
        target = layout.items.get(acted_on) if isinstance(acted_on, str) else None
        if target is not None and (target.get("second") is not None or target.get("start") is not None):
            layout.issue("unable", pointer("items", position[item.id]),
                         f"{acted_on} goes on behind or out of the face it is on, or both ways from its point (its "
                         "second direction), or starts off it: Forge rounds, chamfers and threads such an item in a "
                         "later step")  # fmt: skip
            continue
        if SOLVE[item.kind].threads and isinstance(of, str) and leaning(layout.items.get(of) or item):
            _leaning_thread(item, of, layout, pointer("items", position[item.id]))
        if not isinstance(edges, EdgeSet):
            continue
        target = layout.items.get(edges.of)
        if target is not None and leaning(target) and edges.which not in ("top", "vertical", "joint") and not _far_or_along(
                target, edges.which, layout):  # fmt: skip
            # Its far end's edges and those along its lean are rounded as upright, then leaned (step 5.3); its joint, held
            # by the checks (items.checks._leaning). Its foot is all on its face: it has no other edge there.
            layout.issue("unable", pointer("items", position[item.id], "edges"),
                         f"{edges.of} leans on its face: Forge rounds and chamfers its far end's edges, those along its "
                         "lean, and its joint, where it meets its face; not all of them at once yet")  # fmt: skip


def _far_or_along(target: Item, which: str, layout: Layout) -> bool:
    """Whether a leaning item's edges named one by one are all round its far end, or all along its lean."""
    copies = layout.instances.get(target.id) or []
    up = _direction_of((copies[0].local or copies[0]).normal) if copies else None
    return by_faces(which) and up is not None and len({up in edge for edge in faces_of(which)}) == 1


#: How far past everything made so far a cut through everything is carried (mm): through the air beyond, so its far
#: end is in no face of the part.
THROUGH_PAST = 1.0


def _end_depth(item: Item, face: FlatFace, layout: Layout, at: str) -> tuple[bool, float | None]:
    """A cut through everything or up to a face (item 2b's first step), on a flat face: how deep it goes from its point,
    the same from every point of the face. Through everything: as far as everything made so far reaches behind it, and
    on past it; up to a face: to that face's plane, square to the cut, less its offset. Whether it is placed (False:
    the problem is said), and that depth (None for any other cut). Through the next face (its second step): as deep
    as the preview found it goes (None until it has: the material under its face, as through all)."""
    end = end_of(item)
    if not isinstance(end, (ThroughEverything, ThroughNext, UpToFace)):
        return True, None
    if leaning(item):
        layout.issue("unable", at + pointer("depth"),
                     "Forge cuts a leaning item through everything, through the next face or up to a face in a later "
                     "step")  # fmt: skip
        return False, None
    if isinstance(end, ThroughNext):
        return True, end.reaches
    n, centre = face.frame.n, face.centre
    if layout.motion is not None:  # a turned or leaning item's face, placed upright: where it is moved to (2b's third)
        n, centre = layout.motion.vector(n), layout.motion.point(centre)
    level = sum(centre[k] * n[k] for k in range(3))
    if isinstance(end, ThroughEverything):
        reach = 0.0
        for corner in _placed_corners(layout):
            reach = max(reach, level - sum(corner[k] * n[k] for k in range(3)))
        return True, reach + THROUGH_PAST
    depth = _up_to_from(item, centre, n, layout, at, face.depth_sources)
    if depth is None:
        return False, None
    target, name = end.face.item, end.face.face
    bore = item.get("counterbore")
    if isinstance(bore, Counterbore) and mm(bore.depth) >= depth - EPS:
        layout.problem("question", at + pointer("counterbore"),
                       f"the counterbore ({mm(bore.depth):g} mm deep) is as deep as the hole goes, up to {target}'s "
                       f"{name} face ({depth:g} mm): there's no hole left below it",
                       [bore.depth, *([end.offset] if end.offset is not None else [])])  # fmt: skip
        return False, None
    return True, depth


def _up_to_from(item: Item, point: Vec, n: Vec, layout: Layout, at: str, depth_sources: tuple[Source, ...] = (),
                copy: int | None = None, *, curved: bool = False) -> float | None:  # fmt: skip
    """How deep a cut up to a face goes from ``point``, along ``-n`` (``n`` out of its face): to the plane of that flat
    face of an item with one copy, square to the cut there, less its offset (item 2b's first step; from a curved face,
    each copy from its own point, its fourth). None where it can't be (the problem is said)."""
    end = end_of(item)
    assert isinstance(end, UpToFace)
    target, name = end.face.item, end.face.face
    here = at + pointer("depth", "up_to")
    if target not in layout.instances:
        if target not in layout.items:
            layout.issue("fault", here, f"no item {target!r} to cut up to")
        return None  # not placed: its own problem says why
    if len(layout.instances[target]) != 1:
        layout.issue("unable", here, f"{target} has {len(layout.instances[target])} copies: Forge cuts up to a face of "
                     "an item with one, for now")  # fmt: skip
        return None
    other = layout.faces.get((target, 0), {}).get(name)
    if name not in KINDS[layout.kinds[target]].faces:
        layout.issue("fault", here, f"{target} has no face {name!r}")
        return None
    if not isinstance(other, FlatFace):
        layout.issue("unable", here, f"{target}'s {name} isn't a flat face: Forge cuts up to the plane of a flat face")
        return None
    m = other.frame.n
    which = f"{item.id}" if copy is None else f"{item.id} copy {copy + 1}"
    if abs(abs(sum(m[k] * n[k] for k in range(3))) - 1.0) > EPS:
        if not curved:
            layout.issue("unable", here, f"{target}'s {name} face isn't square to {item.id}: Forge cuts up to a face "
                         "parallel to the one it is cut into, for now")  # fmt: skip
        else:  # from a curved face: square to the cut where it is, as each copy goes in along its own way
            layout.problem("question", here, f"{target}'s {name} face isn't square to {which} where it goes in: "
                           "should it go to a depth, or stand where it is square to it?", _place_values(item))  # fmt: skip
        return None
    offset = mm(end.offset) if end.offset is not None else 0.0
    level = sum(point[k] * n[k] for k in range(3))
    depth = level - sum(other.centre[k] * n[k] for k in range(3)) - offset
    if depth <= EPS:
        layout.problem("question", here, f"the plane of {target}'s {name} face"
                       + (f", {offset:g} mm back," if offset else "") + f" isn't behind {which}'s mouth",
                       [*([end.offset] if end.offset is not None else []), *layout.values_of(depth_sources)])  # fmt: skip
        return None
    return depth


def _next_on(item: Item) -> float | None:
    """How deep a cut through the next face goes, as the preview found it (item 2b's second step); None for any other
    end, or one the preview hasn't found yet."""
    end = end_of(item)
    return end.reaches if isinstance(end, ThroughNext) else None


def _curved_up_to(item: Item, points: Sequence[tuple[Vec, Vec]], layout: Layout, at: str,
                  depth_sources: tuple[Source, ...]) -> list[float] | None:
    """A hole up to a face from a curved face (item 2b's fourth step): each copy's depth from its own point along its
    own way (``points``: each copy's point and its way out of the face), as :func:`_up_to_from`; round the side of what
    stands on a turned or leaning item's face, or on a ball or a cone there, from where it is moved to (``points`` as
    with that face upright, moved by ``layout.motion``: revision 26, item 7). None where one can't be (said), or for
    any other cut ([])."""
    if not isinstance(end_of(item), UpToFace):
        return []
    motion = layout.motion
    if motion is not None:
        points = [(motion.point(point), motion.vector(out)) for point, out in points]
    found = []
    for k, (point, out) in enumerate(points):
        depth = _up_to_from(item, point, out, layout, at, depth_sources, k if len(points) > 1 else None, curved=True)
        if depth is None:
            return None
        found.append(depth)
    return found


def _everything_from(point: Vec, out: Vec, layout: Layout) -> float:
    """How deep a cut through everything goes from a point, into the part along ``-out``: as far as everything made
    so far reaches behind it (each copy's box), and on past it by :data:`THROUGH_PAST` (item 2b; as :func:`_end_depth`
    on a flat face, from each copy's own point and way where they differ: round a side, on a ball or a cone, on a
    turned or leaning item's face)."""
    level = sum(point[k] * out[k] for k in range(3))
    reach = 0.0
    for corner in _placed_corners(layout):
        reach = max(reach, level - sum(corner[k] * out[k] for k in range(3)))
    return reach + THROUGH_PAST


def _placed_corners(layout: Layout) -> Iterator[Vec]:
    """The corners of the box round each copy placed so far that adds to the part, as far as a cut through everything
    goes: a body's or what stands's; letters embossed on a flat face, as high as they stand over a square round their
    ink's box (turned in the face as they may be). A fuzz's hole out through everything in front of a face, letters
    1.32 mm high embossed round its mouth: it went on 1 mm out, as past nothing, and left their tops over it (V2-stage4b-
    0c.md 3.5, revision 28, step 4's sixty-sixth part)."""
    for copies in layout.instances.values():
        for copy in copies:
            if copy.lo is not None and copy.hi is not None:
                yield from itertools.product(*zip(copy.lo, copy.hi, strict=True))
                continue
            item = layout.items.get(copy.item)
            if item is None or not SOLVE[item.kind].embossed(item) or copy.host is None:
                continue
            face = layout.faces.get(copy.host[:2], {}).get(copy.host[2])
            high = item.get("depth")
            if not isinstance(face, FlatFace) or not isinstance(high, Value):
                continue
            r = max((fs.hypot(abs(p.centre[0]) + p.half[0], abs(p.centre[1]) + p.half[1])
                     for p in _covered(item, layout, face)), default=0.0)  # fmt: skip
            frame, o = face.frame, copy.origin
            for a, b, t in itertools.product((-r, r), (-r, r), (0.0, mm(high))):
                yield (o[0] + a * frame.u[0] + b * frame.v[0] + t * copy.normal[0],
                       o[1] + a * frame.u[1] + b * frame.v[1] + t * copy.normal[1],
                       o[2] + a * frame.u[2] + b * frame.v[2] + t * copy.normal[2])


def cut_depth(item: Item, copy: Instance, layout: Layout) -> float | None:
    """How deep a cut goes from its point, as the solver has it: a blind one's depth, one through everything or up to a
    face as it worked it out (item 2b's first step), one through the next face as the preview found it (its second);
    None for one through the material under its face (one through the next face the preview hasn't found yet), or
    none."""
    end = end_of(item)
    if isinstance(end, Blind):
        return mm(end.depth)
    if isinstance(end, (ThroughEverything, ThroughNext, UpToFace)):
        return copy.depth
    return None


def _standing_beyond(item: Item, face: FlatFace, host: tuple[str, int, str], copies: Sequence[Instance],
                     layout: Layout) -> tuple[str, str] | None:  # fmt: skip
    """What stands on the far face of the body a cut goes into, over the cut's mouth there: the body that a blind
    cut deeper than its own would go on into (a knob's bore up through its neck into the knob standing on it), and
    that face's name; None where nothing does, or the body's far face isn't straight across from it.

    A blind cut stays in the body it is cut into and in what that stands on (frame.md): what stands on its far face
    is made on top of it. Made the other way round, the knob first and the neck standing on it, the bore up the neck
    goes on into the knob."""
    name = host[2]
    if name not in _ACROSS or face.depth_model is not None or face.less is not None or face.over is not None:
        return None
    far_key = (host[0], host[1], _ACROSS[name])
    back = layout.faces.get((host[0], host[1]), {}).get(far_key[2])
    if not isinstance(back, FlatFace) or back.local is not None or face.local is not None:
        return None
    far = back.upright()
    if not {*face.axes, *far.axes} <= {"x", "y", "z"}:  # a face's own axes (u, v): placed in them, not the part's
        return None
    across = abs(sum((a - b) * d for a, b, d in zip(far.centre, face.centre, face.frame.n, strict=True)))
    if abs(face.depth_below - across) > EPS:
        return None
    for other_id, instances in layout.instances.items():
        owner = layout.items.get(other_id)
        if owner is None or not SOLVE[owner.kind].solid or other_id == item.id:
            continue
        for other in instances:
            if other.host != far_key or other.local is not None:
                continue
            over = _in_plane(far, other.origin, _outline(owner, layout, far.axes))
            for cut in copies:
                # A drawn or turned outline, by the disc round it.
                mouth = _in_plane(face, cut.origin, _outline(item, layout, face.axes)
                                  or (disc(reach(_covered(item, layout, face))),))  # fmt: skip
                if any(_meet(m, o, far.axes, face.axes) for m in mouth for o in over):
                    return other_id, far_key[2]
    return None


def _most_of_flat(face: FlatFace, positions: Sequence[tuple[float, float]],
                  footprint: Footprint | None = None) -> Callable[[tuple[Part, ...]], float] | None:
    """The most material under a mouth on a flat face, where the face's far side curves or slopes away under it (its
    depth model, or that of what it was cut into or stands on: a hollow ball's floor, a hollow cone's walls, a turned or
    leaning item's, the side of a tube a boss stands on): there a blind cut as deep
    as the least only touches it. None where it is flat: as deep as the material, the cut comes out across a face, or
    onto one beside it (a boss's top over its host's edge), the same as a through cut."""
    below: FlatFace | None = face
    while below is not None and below.depth_model is None:  # down through what it was cut into or stands on
        below = below.less.base if below.less is not None else below.over.host if below.over is not None else None
    if below is None:
        return None
    return lambda mouth: min(face.most_material_under(footprint if footprint is not None else mouth, (p1, p2))
                             for p1, p2 in positions)  # fmt: skip


def _most_round_a_side(face: SideFace, mouth: tuple[Part, ...], angle: float) -> float:
    """The most material a radial cut of that mouth meets round a side: into a round-ended tab's end, the farther of
    its two sides' (:meth:`SideFace._half_exits`); else until it is out all across its mouth."""
    if face.half is not None:
        return max(face._half_exits(reach(mouth), angle))
    return face.most_material_under(mouth, (angle, 0.0))


def _check_depth(item: Item, outline: tuple[Part, ...], material_of: Callable[[tuple[Part, ...]], float],
                 layout: Layout, at: str, sources: Iterable[Source], up_to: float | None = None,
                 most_of: Callable[[tuple[Part, ...]], float] | None = None,
                 beyond: tuple[str, str] | None = None) -> None:  # fmt: skip
    """A blind cut, a counterbore, a countersink or engraving no deeper than the material.

    Each is measured against the least material under its own mouth
    (``material_of`` its outline, centred on the item's position): a hole's
    under its bore, a counterbore's under its own diameter, anything else's
    under its ``outline``. A cut exactly as deep as the material breaks
    through it, the same as a through cut; a counterbore that deep leaves no
    hole below it.

    Where the far side curves or slopes away under the mouth (``most_of``,
    the most material under it, is more), a blind cut exactly as deep as the
    least only touches it there, along a line or at a point: asked about too.
    A set screw's hole into a collar's wall, as deep as the wall, met the
    bore along its middle and was built with its faces touching there (held:
    its surface wasn't closed).

    Deeper than its body, where a body stands on the far face over its mouth
    (``beyond``: a knob's bore up through its neck, the knob standing on the
    neck), it would go on into that body, which a blind cut doesn't: the
    writer's to make the two the other way round, the cut then going on into
    what its body stands on.
    """
    deep: list[tuple[str, float, tuple[Part, ...], list[object], bool]] = []
    end = end_of(item)
    hole = layout.diameters.get(item.id)
    if isinstance(end, Blind) and not (SOLVE[item.kind].embossed(item)):
        mouth = (disc(hole / 2),) if hole is not None else outline
        deep.append(("depth", mm(end.depth), mouth, [end.depth], False))
    if isinstance(end, UpToFace) and up_to is not None:  # as deep as the plane it is cut up to (item 2b's first step)
        mouth = (disc(hole / 2),) if hole is not None else outline
        deep.append(("depth", up_to, mouth, [*([end.offset] if end.offset is not None else [])], False))
    bore = item.get("counterbore")
    if isinstance(bore, Counterbore):
        deep.append(
            (
                "counterbore",
                mm(bore.depth),
                (disc(mm(bore.diameter) / 2),),
                [bore.depth],
                True,
            )
        )
    sink = item.get("countersink")
    if isinstance(sink, Countersink) and hole is not None:
        cone = (
            (mm(sink.diameter) - hole)
            / 2
            / fs.tan(math.radians(degrees(sink.angle)) / 2)
        )
        deep.append(
            (
                "countersink",
                cone,
                (disc(mm(sink.diameter) / 2),),
                [sink.diameter, sink.angle, item.get("diameter")],
                True,
            )
        )
    for name, how_deep, mouth, values, inclusive in deep:
        material = material_of(mouth)
        if name == "depth" and beyond is not None and how_deep > material + 1e-9:
            other, far = beyond
            layout.issue("fault", at + pointer(name),
                         f"{item.id} is {how_deep:g} mm deep, past the {material:g} mm of the body it is cut into, on "
                         f"into {other}, which stands on that body's {far} face: a blind cut stays in its body and "
                         f"what that stands on. Make {other} first, and stand the body {item.id} is cut into on it, "
                         "so that it goes on into it")  # fmt: skip
            continue
        touching = (not inclusive and most_of is not None and abs(how_deep - material) <= 1e-9
                    and most_of(mouth) > material + EPS)  # fmt: skip
        if how_deep > material + 1e-9 or (inclusive and how_deep >= material - 1e-9) or touching:
            layout.problem("question", at + pointer(name),
                           f"{item.id}'s {name} is {how_deep:g} mm deep in {max(round(material, 6), 0.0):g} mm of material"
                           + (", its floor just touching the far side, which falls away under the rest of it"
                              if touching else "") + ": "
                           + ("should it go through, or be shallower?" if name == "depth"
                              else "it leaves no hole below it"),
                           [*values, *layout.values_of(sources)])  # fmt: skip


def _farthest(item: Item, layout: Layout, axes: tuple[str, str], outline: Sequence[Part]) -> float:
    """The farthest an item's outline reaches from its point: its own (a hexagon's, a profile's), or its ``outline``'s
    parts (a fuzz's hexagon right through a ball, taken as wide as the box round it, went 0.09 mm on past where the
    judge has it: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part)."""
    shape = SOLVE[item.kind].shape(item, layout, axes)
    return shape_reach(shape) if shape is not None else reach(outline)


def _standing_outline(item: Item, layout: Layout, axes: tuple[str, str]) -> tuple[Part, ...]:
    """What stands round a side, on a ball or on a cone covers there, about its point, along ``axes``: its outline, or
    its own foot's (an extrusion's box round its outline, a revolution's disc: revision 28, step 4's thirty-fourth and
    thirty-fifth parts)."""
    return _outline(item, layout, axes) or SOLVE[item.kind].foot_outline(item)


def _round_outline_axes(item: Item, face: SideFace) -> tuple[str, str]:
    """A cut's outline's axes round a side: the first round it (named by the axis a slot running round it runs along,
    else the side's reference's first), the second along the side's axis (generated parts 9326, 9861: a slot running
    round a hollowed rod's side, its length taken along the axis by the check of what goes right through into a hollow,
    asked about where it lay over the hollow)."""
    entry = SOLVE[item.kind]
    runs = _choice_of(item, "along") if entry.cut and not entry.round_foot else None
    return (runs, face.axis) if runs is not None and runs != face.axis else (face.reference[0], face.axis)


def _one(kind: str) -> str:
    """A kind with its article: "a block", "an extrusion"."""
    return ("an " if kind[:1] in "aeiou" else "a ") + kind


#: Round a side or on a cone's side, straight along their axis, what stands with its foot's rim on the plane touching
#: it at its point (a revolution's -end's, its side leaving it along it: SolveKind.rim_on_straight) would touch it there,
#: where its foot has no height: a touch OpenCascade doesn't join (V2-stage4b-0c.md 3.5, revision 28, step 4's
#: thirty-second part; place.md).
_RIM_ON_STRAIGHT = ("{} would stand {}, its foot's rim touching the side where its foot has no height: Forge stands "
                    "it so on a ball, not there, for now")  # fmt: skip


#: Round a side or on a cone's side, what stands with its foot following its taper (a cone's) where that would outgrow
#: the side before meeting it all round, or all but run along it (solve._common.taper_meets: V2-stage4b-0c.md 3.5,
#: revision 28, step 4's thirty-seventh part).
_TAPER_PAST = ("{}'s foot, following its taper, would run out past the {} before meeting it all round, or all but "
               "along it (a steep one on a thin one): Forge stands it so where it crosses it, for now")  # fmt: skip
#: So where a ring's bore following its own slope into its foot (a revolution's: its fortieth part) would, or would
#: close or run out through the foot's wall first.
_BORE_PAST = ("{}'s bore, following its slope down into its foot, would run out past the {} before meeting it all "
              "round, or close, or run through the foot's wall first: Forge stands it so where it meets it, for now")  # fmt: skip


def _side_instances(item: Item, face: SideFace, host: tuple[str, int, str], layout: Layout,
                    at: str, first: int) -> list[_Copy]:  # fmt: skip
    place = _place_of(item)
    axis = face.axis
    entry = SOLVE[item.kind]
    if not entry.on_round_side:
        layout.issue("unable", at + pointer("on"),
                     f"on a round side, Forge cuts round holes, keyways and pockets and stands bosses, posts, tabs, "
                     f"ribs, blocks, cylinders, tubes, cones, balls, extrusions and revolutions; not "
                     f"{_one(item.kind)}, for now (a square lug there is a tab)")  # fmt: skip
        return []
    if entry.rim_on_straight(item):
        layout.issue("unable", at + pointer("on"), _RIM_ON_STRAIGHT.format(item.id, "round a side, along its axis"))
        return []
    if not face.outward and isinstance(item.get("countersink"), Countersink):
        # From inside, a countersink's cylinder in front of it and its cone meet in the plane touching the side at its
        # point, a circle the side touches at either end of the line along it there: OpenCascade's cut of it warned or
        # made an invalid solid, but at a few angles round the bore (a fuzz's, V2-stage4b-0c.md 3.5, revision 28,
        # step 4's sixty-sixth part).
        layout.issue("unable", at + pointer("countersink"),
                     f"from inside a bore or a hollow, {item.id}'s countersink would meet the side's surface at a point "
                     "either side of it, in the plane touching the side at its point, which isn't made yet: Forge "
                     "countersinks a hole into a round side from outside it, and counterbores one from inside, for "
                     "now")  # fmt: skip
        return []
    taper = entry.taper_foot(item)
    meets = taper_meets(*taper, face.radius) if taper is not None and face.outward else None
    if taper is not None and face.outward and meets is None:
        layout.issue("unable", at + pointer("on"), _TAPER_PAST.format(item.id, "round side"))
        return []
    bore_foot = entry.bore_taper(item)
    if taper is not None and bore_foot is not None and face.outward and not bore_meets(taper, bore_foot, face.radius):
        layout.issue("unable", at + pointer("on"), _BORE_PAST.format(item.id, "round side"))
        return []
    # How much wider its foot is where it meets the side, following its taper (a cone's: its 37th part), round it.
    spread = max((taper[0] - taper[1]) / taper[2], 0.0) * meets if taper is not None and meets is not None else 0.0
    # A slot round a side (slot.md, "Round a side"): a keyway, along the side's axis, square to the plane touching it;
    # to a depth, right through, through the next face, through everything or up to a face (revision 28, step 4); or
    # one running round the side, its length round it, along an axis square to the side's. A pocket so too, its length
    # round the side and its width along it (pocket.md, "Round a side"). Round the side of what stands on a turned or
    # leaning item's face, as on that face upright (its face is so here).
    flat = entry.cut and not entry.round_foot  # its floor flat: a keyway's or a pocket's
    flat_axes = _round_outline_axes(item, face)
    if place is not None and (
        (place.pattern and not PATTERN_SOLVE[place.pattern.kind].round
         and not (PATTERN_SOLVE[place.pattern.kind].along_a_side and face.half is None))
        or place.concentric
    ):
        layout.issue("unable", at + pointer("place"),
                     "on a round side, Forge places by position along the axis and angle only, and copies in a circle or "
                     "an arc round it or a row along it")  # fmt: skip
        return []
    if place is not None and place.pattern is not None:
        kind = place.pattern.kind
        row = PATTERN_SOLVE[kind].along_a_side
        extra = sorted(
            set(place.pattern.values)
            - ({"step"} if PATTERN_SOLVE[kind].steps_round else {"pitch"} if row else set())
        )
        if extra:
            layout.issue("fault", at + pointer("place", "pattern", kind),
                         f"round a side, a {kind} pattern takes only a count"
                         + (" and a step" if PATTERN_SOLVE[kind].steps_round else " and a pitch" if row else "")
                         + (f", along the side's axis {axis}" if row else "; give the first one's angle as place.angle")
                         + f", not {extra}")  # fmt: skip
            return []
        if row and place.pattern.axis != axis:
            layout.issue("fault", at + pointer("place", "pattern", kind, "axis"),
                         f"round a side, a row runs along the side's axis, {axis}, not {place.pattern.axis}")  # fmt: skip
            return []
    if place is not None and place.turn is not None:
        layout.issue("fault", at + pointer("place", "turn"),
                     "a turn turns an item in a flat face's plane; round a side, place.angle says where round it is")  # fmt: skip
        return []
    if leaning(item):
        layout.issue("fault", at + pointer("tilt"),
                     "a tilt leans an item from square to a flat face; round a side, it stands along the radius")  # fmt: skip
        return []
    position = place.axes.get(axis) if place else None
    if position is not None and position.mode == "side" and not position.to_given:
        layout.assume(at, f"{item.id}: measured from the {position.side} end to its centre, along {axis}; "
                      "the brief doesn't say to its centre or its near edge")  # fmt: skip
    others = [a for a in (place.axes if place else {}) if a != axis]
    if others:
        layout.issue("fault", at + pointer("place", others[0]),
                     f"on a round side, position along {axis} and an angle only")  # fmt: skip
        return []
    if place and place.angle is not None:
        angles = [degrees(place.angle)]
    elif face.half is not None:  # a round-ended tab's end: at its tip, the middle of its half
        angles = [face.middle]
        layout.assume(at, f"{item.id}: at the tip of {host[0]}'s round end; the brief doesn't say where round it")
    else:
        angles = [0.0]
        layout.assume(
            at, f"{item.id}: at 0 degrees around the {axis} axis; any angle would do"
        )
    if place and place.pattern and PATTERN_SOLVE[place.pattern.kind].round:
        count = place.pattern.counts.get("count")
        if count is None:
            layout.issue(
                "fault", at + pointer("place", "pattern"), "say how many around"
            )
            return []
        step_value = place.pattern.values.get("step")
        if face.half is not None and step_value is None:
            layout.issue("fault", at + pointer("place", "pattern"),
                         "round a tab's round end, copies go in an arc over its half, not all round: give the arc's "
                         "step")  # fmt: skip
            return []
        step = degrees(step_value) if step_value is not None else 360.0 / count.n
        angles = [angles[0] + step * k for k in range(count.n)]
    # Right through a tab's round end (revision 28, step 4): past its axis and out of the tab's far flat side, each copy
    # at its own angle; or on down the tab, through its foot and what it stands on (its nineteenth part).
    tab_through = (face.half is not None and entry.cut and isinstance(end_of(item), ThroughAll)
                   and not isinstance(end_of(item), ThroughNext))  # fmt: skip
    # How far it reaches round the side from its point: a hole's radius, a keyway's or a pocket's half size round it;
    # and along the side's axis, a keyway's or a pocket's (a hole's none: its circle).
    round_half = bbox(_outline(item, layout, flat_axes))[0] if flat else layout.diameters.get(item.id, 0.0) / 2
    axis_half = bbox(_outline(item, layout, flat_axes))[1] if flat else None
    # A row along the side (place.md, "On a round side"): copy k (k - (count - 1)/2) * pitch along its axis from the
    # row's centre, from its minus end; from an end, the position is to its nearest copy.
    steps = [0.0]
    if place and place.pattern and PATTERN_SOLVE[place.pattern.kind].along_a_side:
        count, pitch = place.pattern.counts.get("count"), place.pattern.values.get("pitch")
        if count is None or pitch is None:
            layout.issue("fault", at + pointer("place", "pattern"), "say how many along the side, and their pitch")
            return []
        steps = [(k - (count.n - 1) / 2) * mm(pitch) for k in range(count.n)]
    nearest = 0.0
    if position is not None and position.mode == "side":
        nearest = min(steps) if (position.side or "+").startswith("-") else max(steps)
    half = face.length / 2
    # Blame only what binds: the item's size across and the side's radius for
    # "as wide as"; its size along, its place and the side's length for the rest.
    across_values = [*_item_values(item, *_outline_fields(item, flat_axes, 0)),
                     *layout.values_of(face.radius_sources)]  # fmt: skip
    along_values = [*_item_values(item, *_outline_fields(item, flat_axes, 1)),
                    *_place_values(item, axis), *layout.values_of(face.length_sources)]  # fmt: skip
    severs = entry.cut and _is_through(item)
    out: list[_Copy] = []
    footprints: list[
        tuple[float, float, float, float]
    ] = []  # angle, along, half around, half along
    for angle, step in [(a, s) for a in angles for s in steps]:
        turn = _turn(angle)
        r = face.frame.radial(*turn)
        outward = r if face.outward else (-r[0], -r[1], -r[2])
        face_axes: tuple[str, str] | None = None
        motion: Rigid | None = None
        if entry.solid and _direction_of(outward) is None:
            # Standing at an angle that isn't a frame axis's (item 3b's first step): placed as at the frame axis at or
            # below it, then turned with the side about its axis by the rest (as a turned item's faces are moved).
            below = 90.0 * math.floor(angle / 90.0)
            turn = _turn(below)
            r = face.frame.radial(*turn)
            outward = r if face.outward else (-r[0], -r[1], -r[2])
            frame = face.frame
            motion = Rigid.turn_about(frame.origin, frame.n, *_turn(angle - below))
        if entry.solid:
            up = _direction_of(outward)
            if up is None:
                layout.issue("unable", at,
                             f"{item.id} would stand at an angle; Forge builds that in a later stage")  # fmt: skip
                return []
            # Round a side, an item's length runs around it and its width along the axis (an extrusion's outline as on
            # a flat face facing its way out: SolveKind.flat_outline).
            around = next(a for a in "xyz" if a not in (up[1], axis))
            face_axes = FACE_AXES[up] if entry.flat_outline else (around, axis)
            for name in ("along", "thickness_along"):
                chosen = _choice_of(item, name)
                if chosen is not None and chosen not in face_axes:
                    layout.issue("fault", at + pointer(name),
                                 f"{name} is {chosen}; standing out of {up} on a round side it can run along "
                                 f"{around} (around) or {axis} (along the axis)")  # fmt: skip
                    return []
            sizes = dict(zip(face_axes, bbox(_standing_outline(item, layout, face_axes)), strict=True))
            across_size, along_size = sizes[around] + spread, sizes[axis]
        elif flat:  # a keyway's width round the side, its length along it; a pocket's length round it, its width along
            across_size, along_size = bbox(_outline(item, layout, flat_axes))
        else:
            across_size = along_size = reach(_outline(item, layout, (axis, axis)))
        if 2 * across_size >= 2 * face.radius - EPS:
            layout.problem("cant" if severs else "question", at,
                           f"{item.id} ({2 * across_size:g} mm across) is as wide as the round {face.name} it is on "
                           f"(\u00d8{2 * face.radius:g} mm)", across_values)  # fmt: skip
            return []
        if 2 * along_size > face.length + EPS:
            layout.problem("cant" if severs else "question", at,
                           f"{item.id} ({2 * along_size:g} mm) is longer than the {face.name} it is on "
                           f"({face.length:g} mm)", along_values)  # fmt: skip
            return []
        along = (_along(position, half, along_size) if position else 0.0) - nearest + step
        if abs(along) + along_size > half + EPS:
            layout.problem(
                "question",
                at,
                f"{item.id} runs past the end of {host[0]}",
                along_values,
            )
        elif entry.cut and abs(along) + along_size > half - EPS:
            # Its mouth just reaching an end of the side (a slot the side's whole length, splitting a tube into a C):
            # the wall between it and the end is nothing there, as a cut touching a flat face's edge.
            layout.problem("question", at, f"{item.id} touches the end of {host[0]}'s {face.name}: the wall between "
                                           "them would be nothing there", along_values)  # fmt: skip
        if face.half is not None:
            # On a round-ended tab's end, all of it stays on the half: no further round from its middle than a
            # quarter turn, its reach round it from its point included.
            spread = math.degrees(fs.asin(min(across_size / face.radius, 1.0)))
            if abs(math.remainder(angle - face.middle, 360.0)) + spread > 90.0 + EPS:
                layout.problem("question", at,
                               f"{item.id}, at {angle:g}\u00b0, runs off the round end of {host[0]} (its half is "
                               f"from {face.middle - 90.0:g}\u00b0 to {face.middle + 90.0:g}\u00b0 round it)",
                               [*across_values, *_place_values(item)])  # fmt: skip
                return []
        origin = face.frame_at(turn, along).origin
        footprints.append((angle, along, across_size, along_size))
        through = face.half_through(round_half, angle) if tab_through else None
        if tab_through and through is None:  # on down the tab, through its foot and what it stands on
            through = _through_tab_foot(item, face, host, face.frame_at(turn, along), angle, round_half, axis_half,
                                        layout, at)  # fmt: skip
            if through is None:
                return []
        out.append(
            _Copy(
                Instance(item.id, 0, origin, outward, host, face_axes,
                         depth=through if through is not None else _next_on(item)),
                face.wall,
                face.depth_sources,
                motion=motion,
            )
        )  # fmt: skip
    if position is None:
        layout.assume(
            at, f"{item.id}: halfway along the {axis} axis; the brief doesn't say where"
        )
    if len(footprints) > 1:
        _check_round_overlaps(item, face, footprints, layout, at, first)
    up_to: float | None = None
    if entry.cut:  # a hole up to a face, each copy from its own point, from outside or inside (item 2b's fourth step)
        depths = _curved_up_to(item, [(c.instance.origin, c.instance.normal) for c in out], layout, at,
                               face.depth_sources)  # fmt: skip
        if depths is None:
            return []
        if depths:
            out = [replace(c, instance=replace(c.instance, depth=d)) for c, d in zip(out, depths, strict=True)]
            up_to = max(depths)
    if entry.cut:
        # Round a side, only how far the mouth reaches counts: any axes give it; on a round-ended tab's end, where. A
        # keyway's or a pocket's, how far it reaches round the side: along the axis the side is the same all the way.
        if flat and face.half is not None:  # into a tab's round end: its edges' lines through the tab's section
            _check_depth(item, _outline(item, layout, flat_axes),
                         lambda mouth: min(face.material_under((disc(bbox(mouth)[0]),), (angle, 0.0))
                                           for angle in angles), layout, at, face.depth_sources,
                         up_to=up_to, most_of=lambda mouth: min(_most_round_a_side(face, (disc(bbox(mouth)[0]),), angle)
                                                                for angle in angles))  # fmt: skip
        elif flat:
            _check_depth(item, _outline(item, layout, flat_axes),
                         lambda mouth: side_material(face, bbox(mouth)[0]), layout, at, face.depth_sources,
                         up_to=up_to, most_of=lambda mouth: side_most_material(face, bbox(mouth)[0]))  # fmt: skip
        if flat:
            # From outside, its walls facing round the side start where the side falls away under its edges round it:
            # no deeper than that, they are in the air, the cut a flat narrower round it than it says (its size round
            # the side would do nothing). Into a tab's round end so too, all of it on its half (revision 28, step 4's
            # forty-ninth part: a fuzz's pocket at its tip, 0.5 deep where the end fell 0.555 under its edges).
            end = end_of(item)
            shallow = min(depths) if depths else mm(end.depth) if isinstance(end, Blind) else None
            round_half = bbox(_outline(item, layout, flat_axes))[0]
            sag = face.radius - math.sqrt(max(face.radius * face.radius - round_half * round_half, 0.0))
            if face.outward and shallow is not None and shallow <= sag + EPS:
                chord = 2 * math.sqrt(max(shallow * (2 * face.radius - shallow), 0.0))
                layout.problem("question", at + pointer("depth"),
                               f"{item.id} ({shallow:g} mm deep) is no deeper than {host[0]}'s side falls away under "
                               f"its edges round it ({sag:.3g} mm): they would be in the air, the cut a flat "
                               f"{chord:.3g} mm across; deeper, or narrower round the side?",
                               [*_flatten(item.get("depth")), *across_values])  # fmt: skip
        else:
            _check_depth(item, _outline(item, layout, ("x", "y")),
                         lambda mouth: min(face.material_under(mouth, (angle, 0.0)) for angle in angles), layout, at,
                         face.depth_sources, up_to=up_to,
                         most_of=lambda mouth: min(_most_round_a_side(face, mouth, angle) for angle in angles))  # fmt: skip
        bore = face.radius - face.wall
        hole = layout.diameters.get(item.id, 0.0) / 2
        # Right through only: through the next face it is out of the part all across where it first is, through
        # everything it goes on through all that is behind it, both walls and all.
        one_or_both = _is_through(item) and not isinstance(end_of(item), (ThroughNext, ThroughEverything))
        if face.outward and one_or_both and 0 < bore <= hole + EPS:
            layout.problem("question", at + pointer("depth"),
                           f"{item.id} (\u00d8{2 * hole:g} mm) is as wide as the bore of {host[0]} "
                           f"(\u00d8{2 * bore:g} mm): through one wall only, or right across through both?",
                           [item.get("diameter"), *layout.values_of(face.radius_sources)])  # fmt: skip
        if flat and face.outward and one_or_both and 0 < bore <= across_size + EPS:
            layout.problem("question", at + pointer("depth"),
                           f"{item.id} ({2 * across_size:g} mm wide) is as wide as the bore of {host[0]} "
                           f"(\u00d8{2 * bore:g} mm): through one wall only, or right across through both?",
                           across_values)  # fmt: skip
    if entry.solid and not face.outward:
        height = height_of(item)
        if height is not None and height[0] >= 2 * face.radius - EPS:
            layout.problem("question", at,
                           f"{item.id} ({height[0]:g} mm) reaches across the {face.name} (Ø{2 * face.radius:g} mm)",
                           [item.get(height[1]), *layout.values_of(face.sources)])  # fmt: skip
    return out


def _check_round_overlaps(item: Item, face: SideFace, footprints: Sequence[tuple[float, float, float, float]],
                          layout: Layout, at: str, first: int) -> None:  # fmt: skip
    """No two copies round a side overlap, measured where they come closest.

    Copies converge as they go in: holes are compared at the deepest radius
    they reach (a tube's bore for a through hole), and what stands inside a
    bore at its tip. A hole through a solid rod passes the axis and comes
    out on the far side, so its far end is compared too; two such holes
    crossing at the axis (a cross-drilled pin) is how they are meant to be.

    Holes that stop short of the axis are compared as what each sweeps
    across the side's axis, a strip from the side in to where it stops, as
    wide as the hole: far round from each other they head towards each
    other, not side by side (two blind holes on opposite sides of a boss,
    their floors 1.25 mm apart across its axis, were asked about as
    overlapping, their floors' centres nearer than their width: generated
    part 7380).
    """
    entry = SOLVE[item.kind]
    if face.outward and entry.cut:
        end = end_of(item)
        depth = (
            face.wall
            if isinstance(end, ThroughAll)
            else (mm(end.depth) if isinstance(end, Blind) else 0.0)
        )
        inner = face.radius - depth
    elif not face.outward and entry.solid:
        height = height_of(item)
        inner = face.radius - (height[0] if height is not None else 0.0)
    else:
        inner = (
            face.radius
        )  # standing out of a rod, or cut out of a bore: they only spread
    across_axis = inner <= EPS and entry.cut
    radius = face.radius if across_axis else max(inner, 0.0)
    points: list[tuple[float, float]] = []
    owners: list[int] = []
    sizes: list[tuple[float, float]] = []
    for n, (angle, along, half_around, half_along) in enumerate(footprints):
        for turn in (angle, angle + 180.0) if across_axis else (angle,):
            points.append((math.radians(turn), along))
            owners.append(n)
            sizes.append((half_around, half_along))
    round_ = entry.round_foot
    reach_ = 2 * max(max(h) for h in sizes)

    def apart(j: int, i: int) -> tuple[float, float]:
        """How far apart two points are, round the side (the straight line) and along it."""
        return 2 * radius * abs(fs.sin((points[i][0] - points[j][0]) / 2)), abs(
            points[i][1] - points[j][1]
        )

    sweeps = entry.cut and face.outward and EPS < inner < face.radius - EPS

    def strips_meet(j: int, i: int) -> bool:
        """Whether the strips the two sweep across the axis, from the side in to ``inner``, meet."""
        rects = []
        for k in (j, i):
            c, s_ = fs.cos(points[k][0]), fs.sin(points[k][0])
            mid = (face.radius + inner) / 2
            rects.append(((mid * c, mid * s_), (c, s_), (-s_, c), ((face.radius - inner) / 2, sizes[k][0])))
        for _, u, v, _ in rects:  # separated along some side's direction: they don't meet
            for d in (u, v):
                spans = []
                for centre, a, b, (hu, hv) in rects:
                    mid_ = centre[0] * d[0] + centre[1] * d[1]
                    half = hu * abs(a[0] * d[0] + a[1] * d[1]) + hv * abs(b[0] * d[0] + b[1] * d[1])
                    spans.append((mid_ - half, mid_ + half))
                if spans[0][1] <= spans[1][0] + EPS or spans[1][1] <= spans[0][0] + EPS:
                    return False
        return True

    def close(j: int, i: int) -> bool:
        chord, gap_along = apart(j, i)
        if sweeps:
            return gap_along < sizes[i][1] + sizes[j][1] - EPS and strips_meet(j, i)
        if round_:
            return fs.hypot(chord, gap_along) < sizes[i][0] + sizes[j][0] - EPS
        return (
            chord < sizes[i][0] + sizes[j][0] - EPS
            and gap_along < sizes[i][1] + sizes[j][1] - EPS
        )

    if radius > EPS and reach_ < 2 * radius:
        turn_cell = 2 * fs.asin(reach_ / (2 * radius))
    else:
        turn_cell = 2 * math.pi
    pair = first_close_pair(
        points, owners, (turn_cell, reach_), close, wrap=2 * math.pi
    )
    if pair is None:
        return
    j, i = pair
    same = any(
        max(apart(p, q)) <= EPS
        for p in range(len(points)) if owners[p] == j
        for q in range(len(points)) if owners[q] == i
    )  # fmt: skip
    how = "land on each other" if same else "overlap"
    where = (
        ""
        if radius >= face.radius - EPS
        else f" where they meet, {radius:g} mm from the axis"
    )
    layout.problem("question", at, f"copies {first + j + 1} and {first + i + 1} of {item.id} {how}{where}",
                   [*_item_values(item, *_outline_fields(item)), *_place_values(item)])  # fmt: skip


# ----------------------------------------------------------------------
# On a ball's or a dome's surface (item 3b's second step; place.md, "On a ball's surface")
# ----------------------------------------------------------------------
def _ball_instances(item: Item, face: BallFace, host: tuple[str, int, str], layout: Layout,
                    at: str, first: int) -> list[_Copy]:  # fmt: skip
    """Every copy of a hole, a pocket, a boss or a post on a ball's or a dome's surface: placed as at its pole
    (standing on it, or cut into it, as on a face facing that way), then turned about its centre, down to its latitude
    and round to its angle."""
    place = _place_of(item)
    entry = SOLVE[item.kind]
    if not entry.on_ball:
        layout.issue("unable", at + pointer("on"),
                     f"on a ball's surface, Forge cuts round holes, pockets and slots and stands bosses, posts, ribs, tabs, "
                     f"blocks, cylinders, tubes, cones, balls, extrusions and revolutions; not {_one(item.kind)}, for "
                     "now")  # fmt: skip
        return []
    if place is not None and ((place.pattern and not PATTERN_SOLVE[place.pattern.kind].round) or place.concentric):
        layout.issue("unable", at + pointer("place"),
                     "on a ball's surface, Forge places by a latitude and an angle round its pole only")  # fmt: skip
        return []
    if place is not None and place.axes:
        layout.issue("fault", at + pointer("place", next(iter(place.axes))),
                     "on a ball's surface, place gives a latitude and an angle round its pole, not a position along an "
                     "axis")  # fmt: skip
        return []
    if place is not None and place.turn is not None:
        layout.issue("fault", at + pointer("place", "turn"),
                     "a turn turns an item in a flat face's plane; on a ball's surface, place.angle says where round "
                     "its pole it is")  # fmt: skip
        return []
    if leaning(item):
        layout.issue("fault", at + pointer("tilt"),
                     "a tilt leans an item from square to a flat face; on a ball's surface, it stands along its "
                     "radius")  # fmt: skip
        return []
    if place is not None and place.pattern is not None:
        extra = sorted(set(place.pattern.values)
                       - ({"step"} if PATTERN_SOLVE[place.pattern.kind].steps_round else set()))  # fmt: skip
        if extra:
            kind = place.pattern.kind
            layout.issue("fault", at + pointer("place", "pattern", kind),
                         f"round a ball's pole, a {kind} pattern takes only a count"
                         + (" and a step" if PATTERN_SOLVE[kind].steps_round else "")
                         + f"; give the first one's angle as place.angle, not {extra}")  # fmt: skip
            return []
    if place is not None and place.latitude is not None:
        latitude = degrees(place.latitude)
        if not -90.0 - EPS <= latitude <= 90.0 + EPS:
            layout.issue("fault", at + pointer("place", "latitude"),
                         f"a latitude is from -90 to 90 degrees, not {latitude:g}")  # fmt: skip
            return []
    else:
        latitude = 90.0
        layout.assume(at, f"{item.id}: at the top of {host[0]}'s surface, its pole; the brief doesn't say where")
    if place is not None and place.angle is not None:
        angles = [degrees(place.angle)]
    else:
        angles = [0.0]
        if latitude < 90.0 - EPS or (place is not None and place.pattern is not None):
            layout.assume(at, f"{item.id}: at 0 degrees round the pole of {host[0]}; any angle would do")
    if place is not None and place.pattern is not None and PATTERN_SOLVE[place.pattern.kind].round:
        count = place.pattern.counts.get("count")
        if count is None:
            layout.issue("fault", at + pointer("place", "pattern"), "say how many round its pole")
            return []
        step_value = place.pattern.values.get("step")
        step = degrees(step_value) if step_value is not None else 360.0 / count.n
        angles = [angles[0] + step * k for k in range(count.n)]
    up = face.up
    # Its length round the pole (east at its point), its width along its meridian: as round a side. A pocket's so too,
    # its outline on the plane touching the ball at its point, its floor square to the ball's radius there; a slot's
    # along its meridian, running along the pole's axis, or round the pole (revision 28, step 4's twenty-seventh part).
    meridian, east = _REFERENCE[up[1]]
    axes = FACE_AXES[up] if entry.flat_outline else (east, meridian)
    named = curved_named(item, axes, up[1])
    outline = _standing_outline(named, layout, axes)
    far = _farthest(named, layout, axes, outline)
    sizes = [*_item_values(item, *_outline_fields(item, axes)), *layout.values_of(face.radius_sources)]
    severs = entry.cut and _is_through(item)
    floored = entry.cut and not entry.on_curved  # a cut of its own outline, its floor flat (a pocket's)
    if far >= face.radius - EPS:
        layout.problem("cant" if severs else "question", at,
                       f"{item.id} ({2 * far:g} mm across) is as wide as the ball {host[0]} it is on "
                       f"(\u00d8{2 * face.radius:g} mm)", sizes)  # fmt: skip
        return []
    spread = math.degrees(fs.asin(far / face.radius))  # how far round the ball its foot reaches from its point
    if latitude - spread < face.lowest - EPS:
        where = "past the rim of the dome" if face.dome else "into what the ball stands on"
        if not face.dome and not face.standing:
            where = "round past the ball's south pole"
        layout.problem("question", at,
                       f"{item.id}, {spread:g}\u00b0 round the ball from its point at latitude {latitude:g}\u00b0, "
                       f"runs {where}", [*sizes, *([place.latitude] if place is not None else [])])  # fmt: skip
        return []
    if face.inner > 0.0 and not face.into_hollow(far, latitude):
        # Hollowed (revision 28, step 4's twenty-second part): what is cut into it, or stands on it, along its axis
        # meets its hollow all across, over a dome's floor; near its rim it meets the floor or the wall over it first.
        layout.issue("unable", at + pointer("place"),
                     f"{item.id} at latitude {latitude:g}° on {host[0]}, which is hollowed, would meet its floor, "
                     "or the wall over it, before its hollow: Forge places on a hollowed ball's surface where all of "
                     "it is over the hollow, for now")  # fmt: skip
        return []
    # Right through a dome standing on nothing (revision 28, step 4): along its axis, through the dome's centre on its
    # flat face, until it is out of that face all across, ``R + r cot(latitude)`` in (its foot clear of the rim keeps
    # its far side in the flat face: ``r <= R sin(latitude)``). Hollowed, into its hollow all across.
    through_dome: float | None = None
    if severs and face.inner > 0.0 and not isinstance(end_of(item), (ThroughNext, ThroughEverything)):
        through_dome = face.most_material_under(outline, (angles[0], latitude))
    elif severs and face.dome and not isinstance(end_of(item), (ThroughNext, ThroughEverything)):
        c_l, s_l = _turn(latitude)
        through_dome = face.radius + far * c_l / s_l
    frame = face.frame
    pole = face.frame_at((1.0, 0.0), (0.0, 1.0))
    motions: list[Rigid | None] = []
    for angle in angles:
        motion: Rigid | None = None
        if abs(latitude - 90.0) > EPS or abs(math.remainder(angle, 360.0)) > EPS:
            # Down from its pole to its latitude about the line through its centre along v, then round its pole.
            down = Rigid.turn_about(frame.origin, frame.v, *_turn(90.0 - latitude))
            motion = Rigid.turn_about(frame.origin, frame.n, *_turn(angle)).after(down)
        motions.append(motion)
    if entry.cut:
        # Cut into a ball standing in a tube's bore (revision 28, step 4's forty-seventh part): its mouth, from where
        # its outline's farthest reach meets the ball out to its point, clear of the bore's wall.
        sag = face.radius - math.sqrt(max(face.radius * face.radius - far * far, 0.0))
        mouths = [(pole.origin, pole.n) if m is None else (m.point(pole.origin), m.vector(pole.n)) for m in motions]
        if layout.motion is not None:
            mouths = [(layout.motion.point(o), layout.motion.vector(n)) for o, n in mouths]
        if _into_bore_wall(item, host, [((o[0] - sag * n[0], o[1] - sag * n[1], o[2] - sag * n[2]), far) for o, n in mouths]
                           + [(o, far) for o, _ in mouths], layout, at, sizes):  # fmt: skip
            return []
    standing_through: list[float] | None = None
    if severs and face.standing and face.inner <= 0.0 and not isinstance(end_of(item), (ThroughNext, ThroughEverything)):
        # Standing on a face, right through it and on through what it stands on, from its centre on that face as a
        # leaning cut right through it is; a whole ball's lower half, in it, as far again (revision 28, step 4).
        standing_through = _through_standing_dome(item, face, host, [(pole.origin, pole.n) if m is None
                                                                     else (m.point(pole.origin), m.vector(pole.n))
                                                                     for m in motions], far, layout, at)  # fmt: skip
        if standing_through is None:
            return []
    depths: list[float] = []
    if entry.cut:  # a hole up to a face, each copy from its own point (item 2b's fourth step)
        found = _curved_up_to(item, [(pole.origin, pole.n) if m is None else (m.point(pole.origin), m.vector(pole.n))
                                     for m in motions], layout, at, face.depth_sources)  # fmt: skip
        if found is None:
            return []
        depths = found
        _check_depth(item, outline, lambda mouth: face.material_under(mouth, (angles[0], latitude)), layout, at,
                     face.depth_sources, up_to=max(depths) if depths else None,
                     most_of=lambda mouth: face.most_material_under(mouth, (angles[0], latitude)))  # fmt: skip
        end = end_of(item)
        shallow = min(depths) if depths else mm(end.depth) if isinstance(end, Blind) else None
        sag = face.radius - math.sqrt(max(face.radius * face.radius - far * far, 0.0))
        if floored and shallow is not None and shallow <= sag + EPS:
            # Its walls start where the ball falls away under its outline: no deeper than that at its farthest, they
            # are in the air there, its floor coming out of the ball (as round a side).
            layout.problem("question", at + pointer("depth"),
                           f"{item.id} ({shallow:g} mm deep) is no deeper than {host[0]}'s surface falls away under "
                           f"its outline's farthest reach ({sag:.3g} mm): its floor would come out of the ball there; "
                           "deeper, or smaller?", [*_flatten(item.get("depth")), *sizes])  # fmt: skip
            return []
    if len(angles) > 1:
        _check_ball_overlaps(item, face, angles, latitude, far, layout, at, first)
    out: list[_Copy] = []
    for k, motion in enumerate(motions):
        depth = (depths[k] if depths else standing_through[k] if standing_through is not None
                 else through_dome if through_dome is not None else _next_on(item))  # fmt: skip
        out.append(_Copy(Instance(item.id, 0, pole.origin, pole.n, host, axes if entry.solid or floored else None,
                                  depth=depth), face.wall, face.depth_sources, motion=motion))  # fmt: skip
    return out


#: What an item on a ball's surface or a cone's side may name the way it runs by (revision 28, step 4).
_RUNS = ("along", "thickness_along")


def curved_named(item: Item, axes: tuple[str, str], axis: str) -> Item:
    """An item on a ball's surface or a cone's side as each program reads it there: what it runs along (a slot's or a
    rib's ``along``, a tab's ``thickness_along``: slot.md, rib.md, tab.md, "On a ball's surface", "On a cone's side")
    named by ``axes``, its copy's own, the first round the ball's pole (the cone) and the second along its meridian (up
    its slope). The host's own axis (``axis``: the ball's pole's, the cone's) names the second; either other axis, the
    first, as round a side (revision 28, step 4's twenty-seventh and twenty-ninth parts)."""
    fields = dict(item.fields)
    for name in _RUNS:
        chosen = fields.get(name)
        if isinstance(chosen, Choice):
            named = axes[1] if chosen.value == axis else axes[0]
            if named != chosen.value:
                fields[name] = replace(chosen, value=named)
    return item if fields == item.fields else replace(item, fields=fields)


def _through_standing_dome(item: Item, face: BallFace, host: tuple[str, int, str], copies: Sequence[tuple[Vec, Vec]],
                           radius: float, layout: Layout, at: str) -> list[float] | None:  # fmt: skip
    """How far a hole right through a dome, or a whole ball, standing on a flat face goes, each copy from its point and
    way out (revision 28, step 4; place.md, "On a ball's surface"): along its axis to its centre, on the face it stands
    on (its radius), and on through that face's material as a leaning cut right through it is from there
    (:func:`~forge_spec.lean.through_in`), its tilt from the face's normal the copy's ``90 - latitude``; square to it,
    the material under its circle there. A whole ball's lower half is in that material, but out of the far side of a
    face thinner than its radius (sphere.md): its axis, through the centre, is in the ball a radius on from there, and
    every other line of it less, so it goes on the more of the two. None where it can't go (said): moved with what it
    stands on, or standing on a face that isn't flat, or the material under all it crosses not the same (it would come
    out on more than one face, or into a hollow and on)."""
    stands = layout.instances.get(host[0], [])
    base = _host_face(stands[host[1]], layout) if host[1] < len(stands) else None
    if face.local is not None or not isinstance(base, FlatFace) or base.local is not None:
        layout.issue("unable", at + pointer("depth"),
                     f"{item.id} goes right through {host[0]}, which stands on a face that isn't flat, or is moved with "
                     "what it stands on: Forge cuts right through a dome or a ball standing on a flat face of the "
                     "part's own, for now; give it a depth, or go through the next face or through everything")  # fmt: skip
        return None
    frame = base.frame
    big_n = frame.n
    meets = frame.on(face.frame.origin)  # the dome's centre, on that face
    found: list[float] = []
    for _, normal in copies:
        square = sum(normal[k] * big_n[k] for k in range(3))  # its tilt's cosine, the latitude's sine
        tipped = tuple(normal[k] - square * big_n[k] for k in range(3))
        size = math.sqrt(sum(x * x for x in tipped))
        if size <= EPS:  # at its pole: square to the face, the same material under all its circle
            disc_at = (disc(radius),)
            on: float | None = base.material_under(disc_at, meets)
            if on is not None and base.most_material_under(disc_at, meets) - on > EPS:
                on = None
        else:
            way = (sum(tipped[k] * frame.u[k] for k in range(3)) / size, sum(tipped[k] * frame.v[k] for k in range(3)) / size)
            lean = Lean(math.degrees(fs.atan2(size, square)), square, size, way, True)
            on = through_in(base, meets, lean, radius)
        if on is None:
            layout.issue("unable", at + pointer("depth"),
                         f"{item.id}, right through {host[0]} and on through what it stands on, would come out on more "
                         "than one face, or into a hollow and on: Forge cuts right through a dome or a ball standing on "
                         "a face where the material under all it crosses is the same, for now")  # fmt: skip
            return None
        found.append(face.radius + (max(on, face.radius) if face.seated else on))
    return found


def _through_tab_foot(item: Item, face: SideFace, host: tuple[str, int, str], here: Frame, angle: float, half: float,
                      across: float | None, layout: Layout, at: str) -> float | None:  # fmt: skip
    """How far a cut right through a round-ended tab's end goes on down the tab, through its foot and what it stands on,
    from its point (revision 28, step 4's nineteenth part; place.md, "On a round side"): where every line of it reaches
    the foot's plane within the tab (``behind |tan|`` off its middle where its axis does, ``half / cos`` either way
    along its lean, within the end's radius; ``cos`` and ``tan`` of its angle off the half's middle), along its axis to
    there and on through the face's material as a leaning cut right through it goes from where its axis meets it
    (:func:`~forge_spec.lean.through_in`; a keyway's or a pocket's ``across`` either side of its lean, along the tab's
    thickness). None where it can't go (said): some of it out of the tab's side and some on through its foot; the tab
    moved with what it stands on, or standing on a face that isn't flat; or the material under all it crosses not the
    same."""
    stands = layout.instances.get(host[0], [])
    base = _host_face(stands[host[1]], layout) if host[1] < len(stands) else None
    if face.local is not None or not isinstance(base, FlatFace) or base.local is not None:
        layout.issue("unable", at + pointer("depth"),
                     f"right through {host[0]}'s round end, {item.id} would go on down the tab, through its foot into a "
                     "face that isn't flat, or one moved with what it stands on: Forge cuts on through a flat face of "
                     "the part's own, for now; give it a depth, or go through the next face or through everything")  # fmt: skip
        return None
    c, s = _turn(angle - face.middle)
    if c <= EPS or (face.behind * abs(s) + half) / c > face.radius - EPS:
        layout.issue("unable", at + pointer("depth"),
                     f"right through {host[0]}'s round end, {item.id} would come out of the tab's side and go on down "
                     "it through its foot at once: Forge cuts right through a tab's round end where it all comes out "
                     "of its side, or all goes on through its foot, for now; give it a depth, or go through the next "
                     "face or through everything")  # fmt: skip
        return None
    frame, n = base.frame, here.n
    big_n = frame.n
    square = sum(n[k] * big_n[k] for k in range(3))  # its tilt's cosine from the face's normal, in along -n
    t = sum((here.origin[k] - frame.origin[k]) * big_n[k] for k in range(3)) / square
    meets = frame.on((here.origin[0] - t * n[0], here.origin[1] - t * n[1], here.origin[2] - t * n[2]))
    tipped = tuple(n[k] - square * big_n[k] for k in range(3))
    size = math.sqrt(sum(x * x for x in tipped))
    on: float | None
    if size <= EPS:  # down the tab along its middle: square to the face
        mouth = (disc(half if across is None else fs.hypot(half, across)),)
        on = base.material_under(mouth, meets)
        if base.most_material_under(mouth, meets) - on > EPS:
            on = None
    else:
        way = (sum(tipped[k] * frame.u[k] for k in range(3)) / size, sum(tipped[k] * frame.v[k] for k in range(3)) / size)
        on = through_in(base, meets, Lean(math.degrees(fs.atan2(size, square)), square, size, way, True), half, across)
    if on is None:
        layout.issue("unable", at + pointer("depth"),
                     f"{item.id}, right through {host[0]}'s round end and on through what it stands on, would come out "
                     "on more than one face, or into a hollow and on: Forge cuts on through a face where the material "
                     "under all it crosses is the same, for now")  # fmt: skip
        return None
    return t + on


def _cone_instances(item: Item, face: ConeFace, host: tuple[str, int, str], layout: Layout,
                    at: str, first: int) -> list[_Copy]:  # fmt: skip
    """Every copy of a hole, a pocket, a boss or a post on a cone's side (item 3b's third step; place.md, "On a cone's
    side"): at its angle round the axis and its place along it, as round a side; along the cone's normal there. A hole
    goes in along it; a boss or a post is placed as at the frame axis at or below its angle, standing out along the
    radius there, then leaned with the side's slope about its way round and turned about the axis by the rest; a
    pocket so too, cut in as into the plane square to that radius there (revision 28, step 4's twenty-fourth part)."""
    place = _place_of(item)
    entry = SOLVE[item.kind]
    axis = face.axis
    if not entry.on_cone:
        layout.issue("unable", at + pointer("on"),
                     f"on a cone's side, Forge cuts round holes, pockets and slots and stands bosses, posts, ribs, tabs, "
                     f"blocks, cylinders, tubes, cones, balls, extrusions and revolutions; not {_one(item.kind)}, for "
                     "now")  # fmt: skip
        return []
    if entry.rim_on_straight(item):
        layout.issue("unable", at + pointer("on"), _RIM_ON_STRAIGHT.format(item.id, "on a cone's side, up its slope"))
        return []
    taper = entry.taper_foot(item)
    if taper is not None and taper_meets(*taper, min(face.start_radius, face.end_radius)) is None:
        # Its foot following its taper (a cone's: its 37th part) meets the side all round where it is narrowest: a
        # guard, where it is, as round a side.
        layout.issue("unable", at + pointer("on"), _TAPER_PAST.format(item.id, "cone's side, where it is narrowest,"))
        return []
    bore_foot = entry.bore_taper(item)
    if taper is not None and bore_foot is not None \
            and not bore_meets(taper, bore_foot, min(face.start_radius, face.end_radius)):  # fmt: skip
        layout.issue("unable", at + pointer("on"), _BORE_PAST.format(item.id, "cone's side, where it is narrowest,"))
        return []
    floored = entry.cut and not entry.on_curved  # a cut of its own outline, its floor flat (a pocket's)
    if place is not None and ((place.pattern and not PATTERN_SOLVE[place.pattern.kind].round) or place.concentric):
        layout.issue("unable", at + pointer("place"),
                     "on a cone's side, Forge places by position along the axis and angle only")  # fmt: skip
        return []
    if place is not None and place.latitude is not None:
        layout.issue("fault", at + pointer("place", "latitude"),
                     "a latitude places on a ball's surface; on a cone's side, give a position along its axis and an "
                     "angle round it")  # fmt: skip
        return []
    if place is not None and place.pattern is not None:
        extra = sorted(set(place.pattern.values)
                       - ({"step"} if PATTERN_SOLVE[place.pattern.kind].steps_round else set()))  # fmt: skip
        if extra:
            kind = place.pattern.kind
            layout.issue("fault", at + pointer("place", "pattern", kind),
                         f"round a cone, a {kind} pattern takes only a count"
                         + (" and a step" if PATTERN_SOLVE[kind].steps_round else "")
                         + f"; give the first one's angle as place.angle, not {extra}")  # fmt: skip
            return []
    if place is not None and place.turn is not None:
        layout.issue("fault", at + pointer("place", "turn"),
                     "a turn turns an item in a flat face's plane; round a cone, place.angle says where round it is")  # fmt: skip
        return []
    if leaning(item):
        layout.issue("fault", at + pointer("tilt"),
                     "a tilt leans an item from square to a flat face; on a cone's side, it stands square to the side")  # fmt: skip
        return []
    position = place.axes.get(axis) if place else None
    others = [a for a in (place.axes if place else {}) if a != axis]
    if others:
        layout.issue("fault", at + pointer("place", others[0]),
                     f"on a cone's side, position along {axis} and an angle only")  # fmt: skip
        return []
    if position is not None and position.mode == "side" and not position.to_given:
        layout.assume(at, f"{item.id}: measured from the {position.side} end to its centre, along {axis}; "
                      "the brief doesn't say to its centre or its near edge")  # fmt: skip
    if place and place.angle is not None:
        angles = [degrees(place.angle)]
    else:
        angles = [0.0]
        layout.assume(at, f"{item.id}: at 0 degrees around the {axis} axis; any angle would do")
    if place and place.pattern and PATTERN_SOLVE[place.pattern.kind].round:
        count = place.pattern.counts.get("count")
        if count is None:
            layout.issue("fault", at + pointer("place", "pattern"), "say how many around")
            return []
        step_value = place.pattern.values.get("step")
        step = degrees(step_value) if step_value is not None else 360.0 / count.n
        angles = [angles[0] + step * k for k in range(count.n)]
    reference = face.reference
    half = face.length / 2
    c, s = face.lean
    frame = face.frame
    # As round a side: its length round the cone, its width along it (up its slope, once leaned).
    named = curved_named(item, (reference[0], axis), axis)
    across_values = [*_item_values(item, *_outline_fields(named, (reference[0], axis), 0)),
                     *layout.values_of(face.radius_sources)]  # fmt: skip
    along_values = [*_item_values(item, *_outline_fields(named, (reference[0], axis), 1)),
                    *_place_values(item, axis), *layout.values_of(face.length_sources)]  # fmt: skip
    face_axes = (axis, axis)
    if entry.solid or floored:
        up = _direction_of(frame.radial(1.0, 0.0))
        assert up is not None
        around = next(a for a in "xyz" if a not in (up[1], axis))
        face_axes = FACE_AXES[up] if entry.flat_outline else (around, axis)
        sizes = dict(zip(face_axes, bbox(_standing_outline(curved_named(item, face_axes, axis), layout, face_axes)),
                         strict=True))  # fmt: skip
        across_size, along_size = sizes[around], sizes[axis]
    else:
        across_size = along_size = reach(_outline(item, layout, face_axes))
    # Along the axis its foot reaches its width up and down the slope (measured from an end, to its edge so), and
    # a little more where the side curves away under it, round it, at its narrowest there.
    reach_along = along_size * c
    along = _along(position, half, reach_along) if position else 0.0
    if position is None:
        layout.assume(at, f"{item.id}: halfway along the {axis} axis; the brief doesn't say where")
    if 2 * reach_along > face.length + EPS:
        layout.problem("question", at,
                       f"{item.id} ({2 * along_size:g} mm) is longer than the side of {host[0]} it is on "
                       f"({face.length:g} mm along it)", along_values)  # fmt: skip
        return []
    narrowest = min(face.radius_at(along - reach_along), face.radius_at(along + reach_along))
    if across_size >= narrowest - EPS:
        layout.problem("question", at,
                       f"{item.id} ({2 * across_size:g} mm across) is as wide as the side of {host[0]} it is on, "
                       f"there (\u00d8{2 * max(narrowest, 0.0):g} mm)", across_values)  # fmt: skip
        return []
    # Its foot is carried into the cone twice as far as the side falls away under its farthest reach, at its narrowest.
    far = reach(_standing_outline(item, layout, face_axes)) if entry.solid or floored else across_size
    foot = reach_along + 2 * cone_sag(face, narrowest, far) * abs(s)
    if abs(along) + foot > half + EPS:
        layout.problem("question", at, f"{item.id} runs past the end of {host[0]}'s side", along_values)
        return []
    # Right through it (revision 28, step 4; hole.md, "On a cone's side"): until it is out of the cone all across, by
    # its far side or a free end, the same all round it; or on through the end it stands on and what it stands on.
    through_cone: float | None = None
    into_base: list[float] | None = None
    if entry.cut and face.hollow is not None and not face.into_hollow(along, far):
        # Hollowed (revision 28, step 4's twenty-fifth part): what is cut into it along its normal meets its hollow's
        # side all across; near an end it would meet that end's wall first.
        layout.issue("unable", at + pointer("place"),
                     f"{item.id} on {host[0]}, which is hollowed, would meet an end's wall before its hollow: Forge "
                     "cuts into a hollowed cone's side where all of it is over the hollow, for now")  # fmt: skip
        return []
    # A pocket's so too, as a hole as wide as it reaches round its point. Hollowed, into its hollow all across.
    if entry.cut and _is_through(item) and face.hollow is not None \
            and not isinstance(end_of(item), (ThroughNext, ThroughEverything)):  # fmt: skip
        through_cone = face.hollow_through(along, far)
    elif entry.cut and _is_through(item) and not isinstance(end_of(item), (ThroughNext, ThroughEverything)):
        through_cone, low, high = face.through(along, far)
        if (face.joined == "start" and low < EPS) or (face.joined == "end" and high > face.length - EPS):
            into_base = _through_standing_cone(item, face, host, [face.frame_at(_turn(a), along) for a in angles],
                                               far, layout, at)  # fmt: skip
            if into_base is None:
                return []
    depths: list[float] = []
    if entry.cut:  # a hole up to a face, each copy from its own point (item 2b's fourth step)
        found = _curved_up_to(item, [(here.origin, here.n) for here in (face.frame_at(_turn(a), along) for a in angles)],
                              layout, at, face.depth_sources)  # fmt: skip
        if found is None:
            return []
        depths = found
        _check_depth(item, _outline(item, layout, ("x", "y")),
                     lambda mouth: face.material_under(mouth, (0.0, along)), layout, at, face.depth_sources,
                     up_to=max(depths) if depths else None,
                     most_of=lambda mouth: face.most_material_under(mouth, (0.0, along)))  # fmt: skip
        end = end_of(item)
        shallow = min(depths) if depths else mm(end.depth) if isinstance(end, Blind) else None
        sag = cone_sag(face, narrowest, across_size)
        if floored and shallow is not None and shallow <= sag + EPS:
            # Its walls start where the side falls away under its outline round it (straight up its slope): no deeper
            # than that at its narrowest, they are in the air there, its floor coming out of the cone (as round a
            # side).
            layout.problem("question", at + pointer("depth"),
                           f"{item.id} ({shallow:g} mm deep) is no deeper than {host[0]}'s side falls away under "
                           f"its edges round it ({sag:.3g} mm): its floor would come out of the cone there; deeper, or "
                           "narrower round it?", [*_flatten(item.get("depth")), *across_values])  # fmt: skip
            return []
    if entry.cut:
        # Cut into a cone standing in a tube's bore (revision 28, step 4's forty-seventh part): its mouth, from as far
        # as a foot there would be carried into the cone out to its point, clear of the bore's wall.
        sag = 2 * cone_sag(face, narrowest, far)
        mouths = [(here.origin, here.n) for here in (face.frame_at(_turn(a), along) for a in angles)]
        if layout.motion is not None:
            mouths = [(layout.motion.point(o), layout.motion.vector(n)) for o, n in mouths]
        if _into_bore_wall(item, host, [((o[0] - sag * n[0], o[1] - sag * n[1], o[2] - sag * n[2]), far) for o, n in mouths]
                           + [(o, far) for o, _ in mouths], layout, at, across_values):  # fmt: skip
            return []
    if len(angles) > 1:
        _check_cone_overlaps(item, face, angles, along, across_size, layout, at, first)
    material = face.material_under((disc(far if floored else across_size),), (0.0, along))
    out: list[_Copy] = []
    for k, angle in enumerate(angles):
        here = face.frame_at(_turn(angle), along)
        depth = None
        if entry.cut:
            depth = (depths[k] if depths else into_base[k] if into_base is not None
                     else through_cone if through_cone is not None else _next_on(item))  # fmt: skip
        if entry.cut and not floored:
            out.append(_Copy(Instance(item.id, 0, here.origin, here.n, host, None, depth=depth), material,
                             face.depth_sources))  # fmt: skip
            continue
        below = 90.0 * math.floor(angle / 90.0 + EPS)
        upright = face.frame_at(_turn(below), along)
        radial = frame.radial(*_turn(below))
        motion: Rigid | None = None
        if abs(s) > EPS:  # leaned with the slope, about its way round, from the radius to the normal
            motion = Rigid.turn_about(upright.origin, upright.u, c, s)
        if abs(angle - below) > EPS:
            turned = Rigid.turn_about(frame.origin, frame.n, *_turn(angle - below))
            motion = turned if motion is None else turned.after(motion)
        up = _direction_of(radial)
        assert up is not None
        axes = FACE_AXES[up] if entry.flat_outline else (next(a for a in "xyz" if a not in (up[1], axis)), axis)
        out.append(_Copy(Instance(item.id, 0, upright.origin, radial, host, axes, depth=depth), material,
                         face.depth_sources, motion=motion))  # fmt: skip
    return out


def _through_standing_cone(item: Item, face: ConeFace, host: tuple[str, int, str], heres: Sequence[Frame],
                           radius: float, layout: Layout, at: str) -> list[float] | None:  # fmt: skip
    """How far a hole right through a cone's side goes on through the end it stands on, and through what it stands on,
    each copy from its point (revision 28, step 4; place.md, "On a cone's side"): where every line of it leaves the cone
    by that end, within its circle there (the ellipse its circle crosses that end's plane in, ``r / cos`` along its
    lean from where its axis does, its tilt from the face's normal, within it), along its axis to there and on through
    the face's material as a leaning cut right through it goes from where its axis meets it
    (:func:`~forge_spec.lean.through_in`). None where it can't go (said): some of it out of the cone's far side, some
    through the end it stands on; the cone moved with what it stands on, or standing on a face that isn't flat; or the
    material under all it crosses not the same."""
    stands = layout.instances.get(host[0], [])
    base = _host_face(stands[host[1]], layout) if host[1] < len(stands) else None
    if face.local is not None or not isinstance(base, FlatFace) or base.local is not None:
        layout.issue("unable", at + pointer("depth"),
                     f"right through {host[0]}'s side there, {item.id} would go on through the end it stands on, into "
                     "a face that isn't flat, or one moved with what it stands on: Forge cuts on through a flat face of "
                     "the part's own, for now; go through the next face or through everything, or give it a depth")  # fmt: skip
        return None
    frame, big_n = base.frame, base.frame.n
    cone = face.frame
    centre = cone.origin if face.joined == "start" else tuple(cone.origin[k] + face.length * cone.n[k] for k in range(3))
    end_radius = face.start_radius if face.joined == "start" else face.end_radius
    found: list[float] = []
    for here in heres:
        n = here.n
        square = sum(n[k] * big_n[k] for k in range(3))  # its tilt's cosine from the face's normal, in along -n
        t = sum((here.origin[k] - frame.origin[k]) * big_n[k] for k in range(3)) / square if square > EPS else -1.0
        meets: Vec = (here.origin[0] - t * n[0], here.origin[1] - t * n[1], here.origin[2] - t * n[2])
        off = math.sqrt(sum((meets[k] - centre[k]) * (meets[k] - centre[k]) for k in range(3)))
        if t <= 0.0 or off + radius / square > end_radius - EPS:
            layout.issue("unable", at + pointer("depth"),
                         f"right through {host[0]}'s side there, {item.id} would come out of its far side and go on "
                         "through the end it stands on at once: Forge cuts right through a cone's side where it all "
                         "comes out of its far side or a free end, or all goes on through the end it stands on, for "
                         "now; go through the next face or through everything, or give it a depth")  # fmt: skip
            return None
        tipped = tuple(n[k] - square * big_n[k] for k in range(3))
        size = math.sqrt(sum(x * x for x in tipped))
        on: float | None
        if size <= EPS:  # along the axis: square to the face, the same material under all its circle
            disc_at = (disc(radius),)
            on = base.material_under(disc_at, frame.on(meets))
            if base.most_material_under(disc_at, frame.on(meets)) - on > EPS:
                on = None
        else:
            way = (sum(tipped[k] * frame.u[k] for k in range(3)) / size, sum(tipped[k] * frame.v[k] for k in range(3)) / size)
            on = through_in(base, frame.on(meets), Lean(math.degrees(fs.atan2(size, square)), square, size, way, True),
                            radius)  # fmt: skip
        if on is None:
            layout.issue("unable", at + pointer("depth"),
                         f"{item.id}, right through {host[0]} and on through what it stands on, would come out on more "
                         "than one face, or into a hollow and on: Forge cuts on through a face where the material under "
                         "all it crosses is the same, for now")  # fmt: skip
            return None
        found.append(t + on)
    return found


def _check_cone_overlaps(item: Item, face: ConeFace, angles: Sequence[float], along: float, across: float,
                         layout: Layout, at: str, first: int) -> None:  # fmt: skip
    """No two copies round a cone overlap where they come closest: standing ones at their feet, holes where they reach
    deepest (they converge towards its axis); reaching it, at their mouths (as on a ball: _check_ball_overlaps)."""
    entry = SOLVE[item.kind]
    radius = face.radius_at(along)
    if entry.cut:
        end = end_of(item)
        depth = mm(end.depth) if isinstance(end, Blind) else 0.0
        if radius - depth * face.lean[0] > EPS:
            radius -= depth * face.lean[0]
    for j in range(len(angles)):
        for i in range(j):
            turned = math.radians(angles[j] - angles[i])
            chord = 2 * radius * abs(fs.sin(turned / 2))
            if chord < 2 * across - EPS:
                layout.problem("question", at, f"copies {first + i + 1} and {first + j + 1} of {item.id} overlap",
                               [*_item_values(item, *_outline_fields(item)), *_place_values(item)])  # fmt: skip
                return


def _check_ball_overlaps(item: Item, face: BallFace, angles: Sequence[float], latitude: float, far: float,
                         layout: Layout, at: str, first: int) -> None:  # fmt: skip
    """No two copies on a ball's surface overlap where they come closest: standing ones at their feet, holes where they
    reach deepest (they converge towards its centre; holes that reach it meet there, as a cross-drilled ball's, but
    not at their mouths: a fuzz's five holes right through near a ball's top, their mouths overlapping, OpenCascade's
    subtract warned: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fourth part)."""
    entry = SOLVE[item.kind]
    radius = face.radius
    if entry.cut:
        end = end_of(item)
        depth = face.wall if isinstance(end, ThroughAll) else (mm(end.depth) if isinstance(end, Blind) else 0.0)
        if face.radius - depth > EPS:
            radius = face.radius - depth
    c, s = _turn(latitude)
    for j in range(len(angles)):
        for i in range(j):
            turned = math.radians(angles[j] - angles[i])
            # The angle between the two points, seen from the centre, and the chord between them at ``radius``.
            cos_apart = min(1.0, max(-1.0, s * s + c * c * fs.cos(turned)))
            chord = 2 * radius * fs.sin(fs.acos(cos_apart) / 2)
            if chord < 2 * far - EPS:
                layout.problem("question", at, f"copies {first + i + 1} and {first + j + 1} of {item.id} overlap",
                               [*_item_values(item, *_outline_fields(item)), *_place_values(item)])  # fmt: skip
                return


def _make_order(spec: PartSpec, sequence: Sequence[Item], layout: Layout) -> list[str]:
    """Every item's id in the order the part is made (docs/definitions/frame.md, "The order").

    A hollowed body is made whole: itself; the roundings and chamfers of its
    own edges that border no open face, in the spec's order; its shell; then
    those of its edges that border an open face, which round the rim. One
    rounding with edges of both sorts is listed in both places; one that says
    what it is made after isn't one of these. Every other rounding, chamfer
    and thread comes last, in the spec's order, but what is made after one
    after it: as ``sequence`` has them.
    """
    before: dict[str, list[str]] = {}
    after: dict[str, list[str]] = {}
    for item in spec.items:
        edges = item.get("edges")
        if (
            not SOLVE[item.kind].rounding
            or not isinstance(edges, EdgeSet)
            or edges.which == "joint"
            or item.after
        ):
            continue
        shell, target = layout.shells.get(edges.of), layout.items.get(edges.of)
        if shell is None or target is None:
            continue
        opened = shell.get("open")
        open_faces = set(opened.faces) if isinstance(opened, Faces) else set()
        found = [
            pair
            for copy in layout.instances.get(edges.of) or []
            for pair in edges_named(target, edges.which, _direction_of(copy.normal) or "+z", copy, layout)
        ]
        if any(not open_faces & set(pair) for pair in found):
            before.setdefault(edges.of, []).append(item.id)
        if any(open_faces & set(pair) for pair in found):
            after.setdefault(edges.of, []).append(item.id)
    whole = {i for listed in (*before.values(), *after.values()) for i in listed}
    order: list[str] = []
    for item in sequence:
        if SOLVE[item.kind].modifies and (not SOLVE[item.kind].order_rank or item.id in whole):
            continue
        order.append(item.id)
        if item.id in layout.shells:
            order += [
                *before.get(item.id, []),
                layout.shells[item.id].id,
                *after.get(item.id, []),
            ]
    return order


def made_late(layout: Layout) -> dict[str, tuple[str, ...]]:
    """What is made after a rounding, a chamfer or a thread, because it says so or something it waits on does (schema
    1.19): each such item, with those of them it waits on, in the order made. None where nothing says what it is made
    after."""
    if not any(item.after for item in layout.items.values()):
        return {}
    waits: dict[str, set[str]] = {}
    for name in layout.order:
        item = layout.items[name]
        needs = [n for n in depends_on(item) if n in layout.items]
        on = {n for n in needs if SOLVE[layout.items[n].kind].order_rank} | {w for n in needs for w in waits.get(n, ())}
        if on:
            waits[name] = on
    place = {name: n for n, name in enumerate(layout.order)}
    return {name: tuple(sorted(on, key=place.__getitem__)) for name, on in waits.items()
            if not SOLVE[layout.items[name].kind].order_rank and on <= place.keys()}  # fmt: skip


def edges_of(kind: str, which: str, up: str) -> list[tuple[str, str]]:
    """Each edge of an edge set of a body, as the two faces it lies between (docs/definitions/edges.md).

    ``up`` is the way the body rises. A block's vertical edges lie between
    its sides, its top edges between the face it rises to and each side, its
    bottom edges between its base and each side; a round body's top and
    bottom are its ends' rims; a dome's bottom its rim. A joint is not the
    body's alone, and is not listed.

    >>> edges_of("block", "top", "+z")
    [('+z', '+x'), ('+z', '-x'), ('+z', '+y'), ('+z', '-y')]
    >>> len(edges_of("block", "all", "+x"))
    12
    """
    return SOLVE[kind].edges(which, up)


def edges_named(item: Item, which: str, up: str, copy: Instance | None, layout: Layout | None) -> list[tuple[str, str]]:
    """:func:`edges_of`, of one item: a round-ended tab's ``vertical`` and ``top`` run on smoothly into each other, and
    either names all of its rim (tab.md, "Edges"). ``copy``: one of its copies, whose faces say which they lie between."""
    faces = layout.faces.get((item.id, copy.index), {}) if layout is not None and copy is not None else {}
    return SOLVE[item.kind].edges_named(item, which, up, faces)


def _at_its_place(item: Item, first: Instance, up: str, place_at: At, layout: Layout, at: str) -> None:
    """A body at its own place (schema 1.13; frame.md, "A body at its own place"): made as the first body is, its
    origin at its point (an axis not given, 0, said), turned about that point by its own orientation; it must meet
    something made before it, or the part comes apart."""
    point = []
    for axis, value in place_at.axes():
        if value is None:
            layout.assume(at + pointer("at", axis), f"{item.id} is at 0 along {axis}; the brief doesn't say")
            point.append(0.0)
        else:
            point.append(mm(value))
    origin = (point[0], point[1], point[2])
    base = origin
    if item.get("start") is not None:
        layout.issue("fault", at + pointer("start"),
                     f"{item.id} is at its own place: its point is where it starts; move its point")  # fmt: skip
        return
    second = item.get("second")
    if isinstance(second, Value):
        layout.issue("fault", at + pointer("second"),
                     f"{item.id} is at its own place: its second direction is symmetric about its point (its length "
                     "half each way), or none; to go on behind its point, move its point")  # fmt: skip
        return
    if isinstance(second, Symmetric):  # schema 1.14: its length half each way from its point, along its own axis
        height = height_of(item)
        half = height[0] / 2 if height is not None else 0.0
        base = tuple(origin[k] - half * first.normal[k] for k in range(3))  # type: ignore[assignment]
    inst = _standing(item, replace(first, origin=base), up, layout, at, None, None, ())
    inst = replace(inst, origin=origin)
    orientation = item.get("orientation")
    if isinstance(orientation, Orientation):
        motion = Rigid.identity()
        for step in orientation.turns:
            motion = Rigid.turn_about(origin, _axis_vec(step.about.value), *_turn(degrees(step.angle))).after(motion)
        inst = _moved_instance(inst, motion)
        _moved_faces((item.id, inst.index), motion, layout, item)
    layout.instances[item.id] = [inst]
    before = [c for other in layout.instances.values() for c in other if c.item != item.id and c.lo is not None]
    if inst.lo is not None and inst.hi is not None and not any(
        all(inst.lo[k] <= c.hi[k] + EPS and c.lo[k] <= inst.hi[k] + EPS for k in range(3))  # type: ignore[index]
        for c in before
    ):
        layout.problem("cant", at + pointer("at"),
                       f"{item.id} meets nothing made before it where it is: the part would come apart",
                       _place_values(item))  # fmt: skip


def _first_body(item: Item, layout: Layout, at: str) -> Instance:
    up = SOLVE[item.kind].first_up(item, layout, at)
    return Instance(item.id, 0, (0.0, 0.0, 0.0), _dir(up), None)


# ----------------------------------------------------------------------
# The solver
# ----------------------------------------------------------------------
def solve(spec: PartSpec) -> Layout:
    """Place every item of the spec; never guess beyond a recorded assumption."""
    layout = Layout()
    layout.kinds = {item.id: item.kind for item in spec.items}
    layout.items = {item.id: item for item in spec.items}
    position = {item.id: n for n, item in enumerate(spec.items)}
    for item in spec.items:
        of = item.get("of")
        if SOLVE[item.kind].hollows and isinstance(of, str):
            here = pointer("items", position[item.id], "of")
            if of in layout.shells:
                layout.issue(
                    "fault", here, f"{of} is already hollowed by {layout.shells[of].id}"
                )
                continue
            target = layout.kinds.get(of)
            if target is None or not SOLVE[target].body:
                layout.issue("fault", here, f"a shell hollows a body; {of!r} isn't one")
                continue
            if SOLVE[target].bored:
                layout.issue(
                    "fault",
                    here,
                    f"{of} is a tube, hollow already: give its bore instead of a shell",
                )
                continue
            layout.shells[of] = item
    bodies_seen = 0
    sequence = _order(spec, layout)
    for item in sequence:
        at = pointer("items", position[item.id])
        entry = SOLVE[item.kind]
        entry.resolve_diameter(item, at, layout)
        if entry.modifies:
            continue  # rounds, chamfers, shells and threads place nothing themselves
        _check_shape(item, at, layout)
        on = item.get("on")
        if entry.body and not isinstance(on, On):
            place_at = item.get("at")
            if bodies_seen and not isinstance(place_at, At):
                layout.issue("fault", at + pointer("on"),
                             f"only the first body sits on the origin; say what {item.id} stands on, or where it is "
                             "(at)")  # fmt: skip
                layout.unplaced.add(item.id)
                continue
            if not bodies_seen and isinstance(place_at, At):
                layout.issue("fault", at + pointer("at"),
                             f"{item.id} is the first body, which sits on the origin: leave out its at")  # fmt: skip
                layout.unplaced.add(item.id)
                continue
            if not bodies_seen and item.get("start") is not None:
                layout.issue("fault", at + pointer("start"),
                             f"{item.id} is the first body, which sits on the origin: it starts at no face")  # fmt: skip
                layout.unplaced.add(item.id)
                continue
            if not bodies_seen and item.get("second") is not None:
                layout.issue("fault", at + pointer("second"),
                             f"{item.id} is the first body, which sits on the origin: it has no second direction "
                             "(stand the part's bodies on it, or at their own places)")  # fmt: skip
                layout.unplaced.add(item.id)
                continue
            bodies_seen += 1
            first = _first_body(item, layout, at)
            up = _direction_of(first.normal) or "+z"
            if isinstance(place_at, At):  # a body at its own place (schema 1.13): made there, turned about it
                _at_its_place(item, first, up, place_at, layout, at)
                continue
            layout.instances[item.id] = [
                _standing(item, first, up, layout, at, None, None, ())
            ]
            continue
        if entry.body:
            bodies_seen += 1
        if not isinstance(on, On):
            layout.issue(
                "fault", at + pointer("on"), f"say which face {item.id} goes on"
            )
            layout.unplaced.add(item.id)
            continue
        hosts = _host_faces(on, layout, at)
        # Every copy of the face as it names it: an arc of ribs round a side has its far faces turned with it, past
        # its first, at angles that aren't a frame axis's.
        if hosts is None or not all(_names_fit(item, on, face, layout, at) for _, face in hosts):
            layout.unplaced.add(item.id)
            continue
        if entry.cut and item.get("start") is not None and not _cut_starts(item, layout, at):
            layout.unplaced.add(item.id)
            continue
        placed = _runs_kept(item, as_placed(item, _upright(hosts[0][1]), layout), hosts, layout)
        layout.items[item.id] = placed
        made = _place_on_hosts(item, placed, on, hosts, layout, at)
        if made and entry.cut and (item.get("second") is not None or item.get("start") is not None):
            made = _out_of_face(item, made, layout, at)  # schemas 1.15 and 1.16: out of its face too, or from off it
        layout.instances[item.id] = made
        count = item.get("count")
        if isinstance(count, Count) and made and count.n != len(made):
            place = _place_of(item)
            pattern_counts = (
                list(place.pattern.counts.values()) if place and place.pattern else []
            )
            message = (
                f"the count is {count.n}, but the placement makes {len(made)} {item.id}"
            )
            if len(hosts) > 1 and count.n * len(hosts) == len(made):
                # The writer counted one host's copies: a count is the whole part's.
                layout.issue("fault", at + pointer("count"),
                             f"{message}: {count.n} on each of the {len(hosts)} copies of {on.item}; "
                             f"a count is the whole part's, so it is {len(made)}")  # fmt: skip
            elif (
                pattern_counts
            ):  # the brief's own count and pattern may disagree: the person's to settle
                layout.problem(
                    "question", at + pointer("count"), message, [count, *pattern_counts]
                )
            else:  # the writer placed fewer or more than it counted
                layout.issue("fault", at + pointer("count"), message)
        if not made:
            layout.unplaced.add(item.id)
            if not any(i.at == at or i.at.startswith(at + "/") for i in layout.issues):
                layout.issue("fault", at, f"{item.id} was not placed")
    spec = placed_spec(spec, layout)
    _check_exits(spec, layout)
    _check_into_hollows(spec, layout)
    _check_turned_edges(spec, layout, position)
    # Once the bodies are placed: which of a hollowed body's edges border an
    # open face depends on the way it rises.
    layout.order = _make_order(spec, [layout.items[i.id] for i in sequence], layout)
    _check_curved_mouths(spec, layout, position)
    _check_side_within(spec, layout, position)
    _check_swallowed(spec, layout, position)
    _check_wall_touching(spec, layout, position)
    _check_pinched(spec, layout, position)
    _check_letters_held(spec, layout, position)
    _check_closed(spec, layout)
    _check_as_of(spec, layout)
    _check_filled(spec, layout)
    _check_stood_in(spec, layout, position)
    _check_hidden(spec, layout, _check_buried(spec, layout))
    return layout


# ----------------------------------------------------------------------
# A face's own axes (schema 1.4; V2-stage4b-0c.md, 3.3, 1b's third move)
# ----------------------------------------------------------------------
def _spelled(item: Item) -> str | None:
    """How an item names its face's axes: ``"uv"``, by the face's own; ``"xyz"``, by the part's; None if it names none."""
    named = axis_names(item)
    if any(axis in FACE_OWN_AXES for _, axis in named):
        return "uv"
    return "xyz" if named else None


def _in_its_axes(item: Item, face: FlatFace) -> FlatFace:
    """The face with its axes named as the item names them: its own, u and v, where the item names them so or the face
    is turned (whose axes aren't the part's); the part's otherwise. Its frame is the same either way."""
    if face.turn != 0.0 or _spelled(item) == "uv":
        return face.spelled(FACE_OWN_AXES)
    return face


def _upright(face: Face) -> Face:
    """A face of a turned item's as it would be with its item upright; any other as it is."""
    return face.upright()


def _names_fit(item: Item, on: On, face: Face, layout: Layout, at: str) -> bool:
    """An item names a face's axes as the face has them: a turned face's only by its own, u and v; a round side's by
    neither (it is placed along its axis and by angle)."""
    spelled = _spelled(item)
    if spelled is None:
        return True
    where = next(p for p, axis in axis_names(item) if (axis in FACE_OWN_AXES) == (spelled == "uv"))
    if isinstance(face, FlatFace) and not face.axes_are_the_parts and spelled == "xyz":
        layout.issue("fault", at + where,
                     f"face {on.face} of {on.item} is turned with it: name its axes by its own, u and v; the part's "
                     "x, y and z don't run along them")  # fmt: skip
        return False
    if isinstance(face, (SideFace, ConeFace)) and spelled == "uv":
        layout.issue("fault", at + where,
                     f"u and v name a flat face's own axes; round the {on.face} of {on.item}, place along its axis "
                     f"({face.axis}) and by angle")  # fmt: skip
        return False
    if isinstance(face, BallFace) and spelled == "uv":
        layout.issue("fault", at + where,
                     f"u and v name a flat face's own axes; on the {on.face} of {on.item}, place by a latitude and an "
                     f"angle round its pole, and run along its pole's axis ({face.up[1]}) or round it")  # fmt: skip
        return False
    return True


def as_placed(item: Item, face: Face, layout: Layout) -> Item:
    """An item on a face as every program after the solver reads it (schema 1.4): what it names along the face's own
    axes, u and v, named by the part's names for them, and, on a turned face, turned by the face's turn and its own
    (``place.turn``), an item on an aligned plane. An item that names the part's axes on a face that isn't turned is
    itself."""
    if not isinstance(face, FlatFace) or (face.turn == 0.0 and _spelled(item) != "uv"):
        return item
    names = dict(zip(FACE_OWN_AXES, face.part_axes, strict=True))

    def axis(name: str) -> str:
        return names.get(name, name)

    def way(value: str) -> str:
        return value[:-1] + axis(value[-1])

    def pattern_name(name: str) -> str:
        before, _, last = name.rpartition("_")
        return name if last not in names else (before + "_" if before else "") + names[last]

    fields = dict(item.fields)
    for name in ("along", "thickness_along", "tilt_towards"):
        chosen = fields.get(name)
        if isinstance(chosen, Choice):
            fields[name] = replace(chosen, value=way(chosen.value))
    place = _place_of(item)
    if place is not None or face.turn != 0.0:
        place = place or Place({}, None, None, None, None)
        pattern = place.pattern
        if pattern is not None:
            pattern = replace(pattern, values={pattern_name(k): v for k, v in pattern.values.items()},
                              counts={pattern_name(k): c for k, c in pattern.counts.items()},
                              axis=None if pattern.axis is None else axis(pattern.axis))  # fmt: skip
        turn = place.turn
        if face.turn != 0.0:
            own = 0.0 if turn is None else degrees(turn)
            source = turn.provenance if turn is not None else _turn_provenance(face, layout)
            turn = Value(Q(face.turn + own, "deg"), source)
        fields["place"] = replace(place, axes={axis(a): replace(p, side=None if p.side is None else way(p.side))
                                               for a, p in place.axes.items()}, pattern=pattern, turn=turn)  # fmt: skip
    return replace(item, fields=fields)


def _runs_kept(item: Item, placed: Item, hosts: list[tuple[int, Face]], layout: Layout) -> Item:
    """The item as placed (:func:`as_placed`, on its face's first copy), what it runs along named by a face's own axis
    (a slot's or a rib's along, a tab's thickness along) kept so where that is another axis of the part on another
    copy of the face: copies of a face facing different ways (the ends of pegs round a rod's side, or in a tube's
    bore) can have a face's own u the part's y on one and its x on another. Every program after the solver reads it
    on each copy's face as that face's first or second axis (``runs_along``): a fuzz's tab there, its thickness along
    u, crashed the solver, made with its thickness along the second rod's end's normal, and a slot along it was built
    across the rods past the first (V2-stage4b-0c.md 3.5, revision 28, step 4's sixtieth and sixty-first parts)."""
    kept = dict(placed.fields)
    for name in _RUNS:
        first = _choice_of(placed, name)
        if first is not None and any(_choice_of(as_placed(item, _upright(face), layout), name) != first
                                     for _, face in hosts[1:]):  # fmt: skip
            kept[name] = item.fields[name]
    return placed if kept == placed.fields else replace(placed, fields=kept)


def _turn_provenance(face: FlatFace, layout: Layout) -> Provenance:
    """Where a turned face's turn comes from: the turn, as placed, of the item it is the far face of."""
    (owner, _), *_ = face.turn_sources
    turn = _turn_value(layout.items[owner])
    assert turn is not None
    return turn.provenance


def placed_spec(spec: PartSpec, layout: Layout) -> PartSpec:
    """The spec as placed: each item as every program after the solver reads it (:func:`as_placed`)."""
    items = tuple(layout.items.get(item.id, item) for item in spec.items)
    return spec if all(a is b for a, b in zip(items, spec.items, strict=True)) else replace(spec, items=items)


#: A body's face and the face across its material from it, where a cut right through comes out.
_ACROSS = {"+end": "-end", "-end": "+end", **{d: _opposite(d) for d in DIRECTIONS}}


def _in_plane(
    face: FlatFace, origin: Vec, parts: Sequence[Part]
) -> list[tuple[Part, dict[str, float]]]:
    """An outline's parts on a face, each with where its centre is along the face's two frame axes (by name)."""
    a1, a2 = face.axes
    found = []
    for part in parts:
        centre = {
            a1: origin[_INDEX[a1]] + part.centre[0],
            a2: origin[_INDEX[a2]] + part.centre[1],
        }
        found.append((Part((0.0, 0.0), part.half, part.disc), centre))
    return found


def _meet(a: tuple[Part, dict[str, float]], b: tuple[Part, dict[str, float]], b_axes: tuple[str, str],
          a_axes: tuple[str, str]) -> bool:  # fmt: skip
    """Whether two parts on parallel faces, each in its own face's axes, overlap seen along the faces' normal."""
    (pa, ca), (pb, cb) = a, b
    if b_axes != a_axes:  # the far face names its axes the other way round
        pb = Part(pb.centre, (pb.half[1], pb.half[0]), pb.disc)
    first, second = a_axes
    return _parts_overlap(pa, (ca[first], ca[second]), pb, (cb[first], cb[second]))


#: How far past where a cut through the next face comes out a body made after it is in its way (mm).
_CLOSED_PAST = 1.0


def _reach_there(item: Item, inst: Instance, face: BallFace | ConeFace, layout: Layout) -> float:
    """How far from its point what is on a ball's surface or a cone's side reaches about it: its outline's, or its
    foot's, farthest (as it is placed there: _ball_instances, _cone_instances)."""
    if isinstance(face, BallFace):
        axis = face.up[1]
        meridian, east = _REFERENCE[axis]
        axes = inst.face_axes or (FACE_AXES[face.up] if SOLVE[item.kind].flat_outline else (east, meridian))
    else:
        axis = face.axis
        axes = inst.face_axes or (face.reference[0], axis)
    return reach(_standing_outline(curved_named(item, axes, axis), layout, axes))


def _check_curved_mouths(spec: PartSpec, layout: Layout, position: Mapping[str, int]) -> None:
    """A cut on a ball's surface or a cone's side is cut from the plane touching it at its point (place.md, "On a
    ball's surface", "On a cone's side"), flush with it there only: round its mouth, between that plane and the
    surface, it takes what stands there too. Its mouth running under what stands on that surface, made before it, it
    would take a sliver off that one's foot, no thicker than the surface falls away under its mouth: a fuzz's five
    holes round a ball, one under a boss's edge, OpenCascade's subtract warned, every way; on a cone's side, a hole up
    its slope under a boss's foot was built with faces the judge doesn't have (V2-stage4b-0c.md 3.5, revision 28,
    step 4's fifty-fifth part). Asked about, with the values that put them there: the cut made first (what stands
    there standing over it, as on a flat face), or the two apart. Round a side the surface falls away across it only,
    and the sliver is built and judged."""
    made = {name: n for n, name in enumerate(layout.order)}
    standing: dict[tuple[str, int, str], list[Instance]] = {}
    for item in spec.items:
        if SOLVE[item.kind].solid and item.id not in layout.unplaced:
            for inst in layout.instances.get(item.id, []):
                if inst.host is not None:
                    standing.setdefault(inst.host, []).append(inst)
    for item in spec.items:
        if SOLVE[item.kind].cut and item.id not in layout.unplaced and item.id in made:
            _mouth_under(item, standing, made, layout, position[item.id])


def _mouth_under(item: Item, standing: Mapping[tuple[str, int, str], list[Instance]], made: Mapping[str, int],
                 layout: Layout, position: int) -> None:  # fmt: skip
    """The first copy of a cut on a ball's surface or a cone's side whose mouth runs under what stands there, made
    before it, asked about (:func:`_check_curved_mouths`)."""
    for cut in layout.instances.get(item.id, []):
        if cut.host is None or cut.host not in standing:
            continue
        face = layout.faces.get(cut.host[:2], {}).get(cut.host[2])
        if not isinstance(face, (BallFace, ConeFace)):
            continue
        mine = _reach_there(item, cut, face, layout)
        for there in standing[cut.host]:
            if made.get(there.item, len(made)) > made[item.id]:
                continue  # made after it: standing over its mouth, as on a flat face (_check_mouth_covered)
            stood = layout.items[there.item]
            theirs = _reach_there(stood, there, face, layout)
            if isinstance(face, BallFace):
                # Round a ball, each covers the cap within its reach of its axis: they overlap where the angle
                # between their axes, from its centre, is less than the two caps' together.
                cos_apart = min(1.0, max(-1.0, sum(cut.normal[k] * there.normal[k] for k in range(3))))
                caps = sum(fs.asin(min(r / face.radius, 1.0)) for r in (mine, theirs))
                met = fs.acos(cos_apart) < caps - EPS / face.radius
            else:
                met = fs.hypot(*(cut.origin[k] - there.origin[k] for k in range(3))) < mine + theirs - EPS
            if not met or _apart_there(item, cut, stood, there, layout):
                continue
            values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                      *_item_values(stood, *_outline_fields(stood)), *_place_values(stood)]  # fmt: skip
            layout.problem("question", pointer("items", position),
                           f"{item.id} copy {cut.index + 1}'s mouth on {cut.host[0]}'s {cut.host[2]} runs under "
                           f"{stood.id} copy {there.index + 1}, made before it, and would take a sliver off its "
                           f"foot: should {item.id} be made first ({stood.id} standing over it), or clear of "
                           "it?", values)  # fmt: skip
            return


def _apart_there(item: Item, cut: Instance, stood: Item, there: Instance, layout: Layout) -> bool:
    """Whether a cut's mouth on a ball's surface or a cone's side and the foot of what stands there, each held as the
    circle within its reach (:func:`_mouth_under`), are apart as they are: each outline as it lies (as it stands
    upright, moved onto the surface; a round hole's, the circle about its point), seen along the cut's axis (a
    generated part's hole on a cone's side 1 mm below a post's foot, the circle round the post's corners reaching it:
    V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-eighth part). False where either isn't held so."""
    n = cut.normal
    rough = (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0)
    across = (rough[1] * n[2] - rough[2] * n[1], rough[2] * n[0] - rough[0] * n[2], rough[0] * n[1] - rough[1] * n[0])
    size = fs.hypot(*across)
    t1 = (across[0] / size, across[1] / size, across[2] / size)
    t2 = (n[1] * t1[2] - n[2] * t1[1], n[2] * t1[0] - n[0] * t1[2], n[0] * t1[1] - n[1] * t1[0])

    def seen(p: Vec) -> tuple[float, float]:
        d = (p[0] - cut.origin[0], p[1] - cut.origin[1], p[2] - cut.origin[2])
        return (d[0] * t1[0] + d[1] * t1[1] + d[2] * t1[2], d[0] * t2[0] + d[1] * t2[1] + d[2] * t2[2])

    def outline(owner: Item, inst: Instance) -> list[Shape] | None:
        local = inst.local
        if inst.frame is None or local is None or local.face_axes is None:
            parts = _outline(owner, layout, ("x", "y"))
            if len(parts) == 1 and parts[0].disc and parts[0].centre == (0.0, 0.0) and inst.direction is None:
                return [Shape.disc(seen(inst.origin), parts[0].half[0])]  # round: the same however it lies
            return None
        if inst.direction is not None:
            return None
        e1, e2 = _axis_vec(local.face_axes[0]), _axis_vec(local.face_axes[1])
        c, frame = local.origin, inst.frame

        def on(a: float, b: float) -> tuple[float, float]:
            return seen(frame.point((c[0] + a * e1[0] + b * e2[0], c[1] + a * e1[1] + b * e2[1],
                                     c[2] + a * e1[2] + b * e2[2])))  # fmt: skip

        found = []
        for part in _outline(owner, layout, local.face_axes):
            (m1, m2), (h1, h2) = part.centre, part.half
            if part.disc:
                found.append(Shape.disc(on(m1, m2), h1))
                continue
            corners = [on(m1 + a * h1, m2 + b * h2) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            found.append(Shape.of(corners[0], [(q, None, False) for q in (*corners[1:], corners[0])]))
        return found or None

    mouth, feet = outline(item, cut), outline(stood, there)
    if mouth is None or feet is None:
        return False
    return not any(shapes_overlap(m, f) or pieces_apart(m.pieces, f.pieces) < 1e-3 for m in mouth for f in feet)


def _check_closed(spec: PartSpec, layout: Layout) -> None:
    """A cut through everything (item 2b's first step) goes on past everything made before it; a body made after it in
    its way would close it, the cut ending in that body, which isn't through everything: asked about, with the values
    that put them there.

    In its way: across the stretch it goes behind its mouth, and over its mouth seen along its axis, where the body
    stands on a face parallel to the cut's (its foot against the mouth's outline); else its box against the box round
    the mouth.
    """
    position = {item.id: n for n, item in enumerate(spec.items)}
    made: dict[str, int] = {}
    for k, item_id in enumerate(layout.order):
        made.setdefault(item_id, k)

    def owners_after(item: Item) -> list[Item]:
        return [owner for owner in spec.items if SOLVE[owner.kind].solid and owner.id not in layout.unplaced
                and made.get(owner.id, -1) > made.get(item.id, -1)]  # fmt: skip

    for item in spec.items:
        end = end_of(item)
        if not SOLVE[item.kind].cut or not isinstance(end, (ThroughEverything, ThroughNext)) or item.id in layout.unplaced:
            continue
        closable = isinstance(end, ThroughNext) and not end.as_of  # as the part stood earlier, it may end in the material
        # Through the next face, it comes out at its depth: a body made after it standing over where it does closes it.
        past = _CLOSED_PAST if closable else 0.0
        how = "goes through the next face" if isinstance(end, ThroughNext) else "goes through everything made before it"
        for cut in layout.instances.get(item.id, []):
            face = layout.faces.get(cut.host[:2], {}).get(cut.host[2]) if cut.host is not None else None
            if cut.depth is None:
                continue
            if not isinstance(face, FlatFace) or face.local is not None:
                # Round a side or a bore, on a ball or a cone, or on a turned or leaning item's face (item 2b's third
                # step): the box round all it sweeps where it is, as wide as its mouth's widest every way square to
                # it; through the next face, on past where it comes out (generated part 5188: a hole through the next
                # face from a turned post's side, a pin through the plate beside the post, not in its way).
                _check_closed_swept(item, cut, owners_after(item), layout, position[item.id], how, past)
                continue
            n = face.frame.n
            level = sum(cut.origin[k] * n[k] for k in range(3))
            outline = _outline(item, layout, face.axes)
            mouth_turned = turned_outline(item, layout, face.axes)
            for owner in spec.items:
                if (not SOLVE[owner.kind].solid or owner.id in layout.unplaced
                        or made.get(owner.id, -1) <= made.get(item.id, -1)):  # fmt: skip
                    continue
                for other in layout.instances.get(owner.id, []):
                    if other.lo is None or other.hi is None:
                        continue
                    behind = [level - sum(c[k] * n[k] for k in range(3))
                              for c in itertools.product(*zip(other.lo, other.hi, strict=True))]  # fmt: skip
                    if max(behind) <= EPS or min(behind) >= cut.depth + past - EPS:
                        continue
                    if not _in_its_way(outline, mouth_turned, cut, face, owner, other, layout):
                        continue
                    values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                              *_item_values(owner, *_outline_fields(owner)), *_place_values(owner)]  # fmt: skip
                    layout.problem("question", pointer("items", position[item.id]),
                                   f"{item.id} copy {cut.index + 1} {how}, and {owner.id} copy {other.index + 1}, "
                                   f"made after it, stands in its way: should {owner.id} be cut through too (made "
                                   f"first), or {item.id} stop short of it?", values)  # fmt: skip
                    break


#: How far out of a face a point is taken to ask what is there (mm): a face lying inside another body there.
_OUT = 1e-3


def _inside_body(item: Item, copy: Instance, p: Vec, layout: Layout) -> bool:
    """Whether a point lies strictly inside a copy of a body or of what stands, as its kind makes it
    (``SolveKind.holds_point``): moved with what it stands on, where it is upright; a box turned in its face, within
    its turned outline straight out of the face to its height (``prism``); hollowed, in its walls
    (:func:`_in_the_wall`);
    leaning, a round one along its lean, a box within its cross-section (:func:`_inside_leaning_box`). False where that
    isn't known here, said nothing of then."""
    if copy.frame is not None:
        return copy.local is not None and _inside_body(item, copy.local, copy.frame.inverse().point(p), layout)
    if item.id in layout.shells and not _in_the_wall(item, copy, _turned_back(item, copy, _leaned_back(copy, p)), layout):
        return False
    entry = SOLVE[item.kind]
    if copy.direction is not None:  # leaning, in front of its face: a round one along its lean
        o, n = copy.origin, copy.normal
        if sum((p[k] - o[k]) * n[k] for k in range(3)) <= EPS:
            return False
        if not entry.round:
            return _inside_leaning_box(item, copy, p, layout)
        d = copy.direction  # (its foot carried down to the face on the side away from its lean: the same section there)
        below = max(2.0 * EPS - sum((p[k] - o[k]) * d[k] for k in range(3)), 0.0)
        return entry.holds_point(item, replace(copy, normal=d), (p[0] + below * d[0], p[1] + below * d[1], p[2] + below * d[2]),
                                 layout)  # fmt: skip
    place = _place_of(item)
    if place is None or place.turn is None or not entry.prism:  # a round one turned is the same; an extrusion its own
        behind, longer = _behind(item) if entry.solid else (0.0, 0.0)
        if behind or longer:
            # Started off its face, or going on behind it (schema 1.14, 1.16): its base so far behind the face, and
            # so much longer (a fuzz's rod 15 mm across sunk 2.33 mm into a threaded rod's end, the thread's groove
            # there: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-fourth part).
            made = _lengthened(item, longer, Layout(), "")
            if made is None:
                return False
            n = copy.normal
            base = (copy.origin[0] - behind * n[0], copy.origin[1] - behind * n[1], copy.origin[2] - behind * n[2])
            return entry.holds_point(made, replace(copy, origin=base), p, layout)
        return entry.holds_point(item, copy, p, layout)
    face = layout.faces.get((copy.host[0], copy.host[1]), {}).get(copy.host[2]) if copy.host is not None else None
    height = height_of(item)
    if not entry.prism or not isinstance(face, FlatFace) or height is None:
        return False
    face = _in_its_axes(item, face.upright())
    outline = turned_outline(item, layout, face.axes)
    if outline is None:
        return False
    n, o = copy.normal, copy.origin
    t = sum((p[k] - o[k]) * n[k] for k in range(3))
    (h1, h2), (q1, q2) = face.frame.on(o), face.frame.on(p)
    at = (q1 - h1, q2 - h2)
    return EPS < t < height[0] - EPS and outline.inside(at) and outline.distance(at) > EPS


def _leaned_back(copy: Instance, p: Vec) -> Vec:
    """Where a point of a leaning copy is with it upright: turned back about the point it stands at, from its direction
    to its face's normal; itself, of one that doesn't lean."""
    if copy.direction is None:
        return p
    o, n, d = copy.origin, copy.normal, copy.direction
    c = sum(n[k] * d[k] for k in range(3))
    out = [d[k] - c * n[k] for k in range(3)]
    s = fs.hypot(*out)
    if s <= 0.0:
        return p
    way = [x / s for x in out]
    rel = [p[k] - o[k] for k in range(3)]
    up = sum(rel[k] * d[k] for k in range(3))
    along = sum(rel[k] * (c * way[k] - s * n[k]) for k in range(3))
    # What is across its lean stays: less what is along the way it leans and its face's normal, both before and after.
    was, high = sum(rel[k] * way[k] for k in range(3)), sum(rel[k] * n[k] for k in range(3))
    x, y, z = (p[k] + (along - was) * way[k] + (up - high) * n[k] for k in range(3))
    return x, y, z


def _turned_back(item: Item, copy: Instance, p: Vec) -> Vec:
    """Where a point of a copy turned in its face (``place.turn``) is with it unturned, as it stands upright."""
    place = _place_of(item)
    if place is None or place.turn is None:
        return p
    c, s = _turn(degrees(place.turn))
    o, n = copy.origin, copy.normal
    rel = [p[k] - o[k] for k in range(3)]
    high = sum(rel[k] * n[k] for k in range(3))
    flat = [rel[k] - high * n[k] for k in range(3)]
    across = [n[1] * flat[2] - n[2] * flat[1], n[2] * flat[0] - n[0] * flat[2], n[0] * flat[1] - n[1] * flat[0]]
    x, y, z = (o[k] + high * n[k] + c * flat[k] - s * across[k] for k in range(3))
    return x, y, z


def _inside_leaning_box(item: Item, copy: Instance, p: Vec, layout: Layout) -> bool:
    """Whether a point in front of its face lies strictly inside a leaning box (a block, a post): within its
    cross-section, turned with it, and short of its far end, along its lean (V2-stage4b-0c.md 3.3)."""
    face = layout.faces.get((copy.host[0], copy.host[1]), {}).get(copy.host[2]) if copy.host is not None else None
    height = height_of(item)
    if not isinstance(face, FlatFace) or height is None:
        return False
    face = _in_its_axes(item, face.upright())
    sizes = SOLVE[item.kind].turnable(item, layout, face.axes)
    if sizes is None:
        return False
    behind, longer = _behind(item)
    q, o, n = _leaned_back(copy, p), copy.origin, copy.normal
    if sum((q[k] - o[k]) * n[k] for k in range(3)) >= height[0] - behind + longer - EPS:
        return False
    h1, h2, r = sizes
    section, place = Shape.rect((0.0, 0.0), (h1, h2), (r, r, r, r)), _place_of(item)
    if place is not None and place.turn is not None:
        section = section.turned(*_turn(degrees(place.turn)))
    (g1, g2), (q1, q2) = face.frame.on(o), face.frame.on(q)
    at = (q1 - g1, q2 - g2)
    return section.inside(at) and section.distance(at) > EPS


def _in_the_wall(item: Item, copy: Instance, p: Vec, layout: Layout) -> bool:
    """Whether a point of a hollowed body, as it stands upright and unturned, is in its walls, not in its hollow: out of
    the box round it, or in that box round a round one (a rod's, a ball's, a cone's: the wall rises either side of what
    stands on the hollow's side: a fuzz's threaded rod there, its groove at its foot in the wall). False where the
    hollow isn't known."""
    cavity = layout.cavities.get((item.id, copy.index))
    if cavity is not None and not all(cavity[0][k] - EPS <= p[k] <= cavity[1][k] + EPS for k in range(3)):
        return True
    faces = layout.faces.get((item.id, copy.index), {})
    inner, side, ball = faces.get("inner side"), faces.get("side"), faces.get("surface")
    if isinstance(ball, BallFace) and ball.inner > 0.0:
        # (A dome's hollow stands on its floor, over its flat face, which is through the ball's centre.)
        if ball.floor > 0.0 and sum((p[k] - ball.centre[k]) * copy.normal[k] for k in range(3)) < ball.floor - EPS:
            return True
        return fs.hypot(*(p[k] - ball.centre[k] for k in range(3))) > ball.inner + EPS
    round_: Face | None = inner if isinstance(inner, SideFace) else None
    if isinstance(side, ConeFace) and side.hollow is not None:
        round_ = side.upright().inner()
    if cavity is None or not isinstance(round_, (SideFace, ConeFace)):
        return False
    frame = round_.upright().frame
    along = sum((p[k] - frame.origin[k]) * frame.n[k] for k in range(3))
    across = fs.hypot(*(p[k] - frame.origin[k] - along * frame.n[k] for k in range(3)))
    radius = round_.radius if isinstance(round_, SideFace) else round_.radius_at(along - round_.length / 2)
    return across > radius + EPS


def _in_a_cut(copy: Instance, layout: Layout) -> bool:
    """Whether a copy is on a cut's face, or on what stands on one (a hole into a boss on a pocket's floor): in the
    cut's room, which the bodies' own material, read alone (:func:`_inside_body`), doesn't leave."""
    seen = 0
    while copy.host is not None and seen < 64:
        owner = layout.items.get(copy.host[0])
        if owner is None:
            return False
        if SOLVE[owner.kind].cut:
            return True
        copies = layout.instances.get(owner.id) or []
        if copy.host[1] >= len(copies):
            return False
        copy, seen = copies[copy.host[1]], seen + 1
    return False


class _Boxes:
    """Copies, each found by a point within the box round it (``lo``, ``hi``), in the order given: a grid of cells as
    wide as the boxes' middle size, each copy in those its box meets; one with no box, or meeting very many, always
    (3000 posts on a plate and 3000 holes under them were each asked of every post: V2-stage4b-0c.md 3.5, revision
    28, step 4's fifty-third part)."""

    _MOST = 512

    def __init__(self, entries: Sequence[tuple[Item, Instance]]) -> None:
        self.entries = list(entries)
        sized = [c for _, c in self.entries if c.lo is not None and c.hi is not None]
        sizes = sorted(max(c.hi[k] - c.lo[k] for k in range(3)) for c in sized)  # type: ignore[index]
        self.cell = max(sizes[len(sizes) // 2], 1e-3) if sizes else 1.0
        self.always: list[int] = []
        self.cells: dict[tuple[int, int, int], list[int]] = {}
        for n, (_, c) in enumerate(self.entries):
            if c.lo is None or c.hi is None:
                self.always.append(n)
                continue
            lo = [math.floor((c.lo[k] - EPS) / self.cell) for k in range(3)]
            hi = [math.floor((c.hi[k] + EPS) / self.cell) for k in range(3)]
            if math.prod(h - lo_ + 1 for lo_, h in zip(lo, hi, strict=True)) > self._MOST:
                self.always.append(n)
                continue
            for cell in itertools.product(*(range(a, b + 1) for a, b in zip(lo, hi, strict=True))):
                self.cells.setdefault((cell[0], cell[1], cell[2]), []).append(n)

    def near(self, p: Vec) -> list[tuple[Item, Instance]]:
        """The copies whose boxes hold ``p`` (within EPS), and those with none, in the order given."""
        cell = (math.floor(p[0] / self.cell), math.floor(p[1] / self.cell), math.floor(p[2] / self.cell))
        found = []
        for n in sorted({*self.cells.get(cell, ()), *self.always}):
            owner, c = self.entries[n]
            if c.lo is None or c.hi is None or all(c.lo[k] - EPS <= p[k] <= c.hi[k] + EPS for k in range(3)):
                found.append((owner, c))
        return found


def _check_buried(spec: PartSpec, layout: Layout) -> set[str]:
    """What is on a face where the face lies inside another body (a copy of the same, or another, standing elsewhere):
    standing there all within that body (its foot and as far out as it reaches, along its way), it would be lost in
    it; cut there, its mouth closed by it (a fuzz's ball on the face of a block's copy inside the copy beside it, the
    ball nowhere on the part). Asked about, with the values that
    put them there. What stands on the same face over a cut made before it is a lid, as drafted (_check_mouth_covered);
    a body at its own place, or going on behind its face, over a cut's mouth is asked about by _check_filled. What
    it asks about, by id."""
    position = {item.id: n for n, item in enumerate(spec.items)}
    asked: set[str] = set()
    behind = {key[0] for key in layout.behind}
    bodies = [owner for owner in spec.items if SOLVE[owner.kind].solid and owner.id not in layout.unplaced]
    boxes = _Boxes([(owner, other) for owner in bodies for other in layout.instances.get(owner.id, [])])
    for item in spec.items:
        if item.id in layout.unplaced:
            continue
        cut = SOLVE[item.kind].cut
        for copy in layout.instances.get(item.id, []):
            # A cut's face (a pocket's floor), and what stands on one, have the cut's own room round them, inside the
            # body it is cut into.
            if copy.host is None or _in_a_cut(copy, layout):
                continue
            n, o = copy.normal, copy.origin
            points = [(o[0] + _OUT * n[0], o[1] + _OUT * n[1], o[2] + _OUT * n[2])]
            if not cut:  # all of it: its foot and as far out along its way as it reaches
                if copy.lo is None or copy.hi is None:
                    continue
                far = max(sum((c[k] - o[k]) * n[k] for k in range(3))
                          for c in itertools.product(*zip(copy.lo, copy.hi, strict=True))) - _OUT  # fmt: skip
                points.append((o[0] + far * n[0], o[1] + far * n[1], o[2] + far * n[2]))
            found = None
            for owner, other in boxes.near(points[0]):
                if owner.id == item.id or (cut and (isinstance(owner.get("at"), At) or owner.id in behind)):
                    continue
                if (owner.id, other.index) == copy.host[:2]:
                    continue
                if other.host == copy.host:
                    # Standing on the same face, all of it within the other (a post inside a block standing round it:
                    # a fuzz's, its top edges rounded, OpenCascade found none: V2-stage4b-0c.md 3.5, revision 28, step
                    # 4's fifty-seventh part); a cut there is a lid's, as drafted. Its box's corners, the middles of
                    # its edges and faces and its middle, each within it (the other bored or hollowed, its middle may
                    # be in the bore: a tab in a tube's bore, wider than it, isn't lost in the tube).
                    if cut or copy.lo is None or copy.hi is None or copy.local is not None:
                        continue
                    grid = [tuple(o[k] + (c[k] - o[k]) * (1.0 - 1e-6) + _OUT * n[k] for k in range(3))
                            for c in itertools.product(*((lo, (lo + hi) / 2, hi)
                                                         for lo, hi in zip(copy.lo, copy.hi, strict=True)))]  # fmt: skip
                    if all(_inside_body(owner, other, q, layout) for q in grid):  # type: ignore[arg-type]
                        found = (owner, other)
                        break
                    continue
                if other.host is not None and other.host[0] == item.id:
                    continue
                if all(_inside_body(owner, other, q, layout) for q in points):
                    found = (owner, other)
                    break
            if found is None:
                continue
            owner, other = found
            asked.add(item.id)
            values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                      *_item_values(owner, *_outline_fields(owner)), *_place_values(owner)]  # fmt: skip
            if other.host == copy.host:
                layout.problem("question", pointer("items", position[item.id]),
                               f"{item.id} copy {copy.index + 1} stands on {copy.host[0]} copy {copy.host[1] + 1}'s "
                               f"{copy.host[2]} face all within {owner.id} copy {other.index + 1}, which stands there "
                               f"too: it would be lost in it. Should it stand clear of {owner.id}, or be left "
                               "out?", values)  # fmt: skip
                break
            what = "its mouth would be closed by it" if cut else "it would be within it"
            layout.problem("question", pointer("items", position[item.id]),
                           f"{item.id} copy {copy.index + 1} is on {copy.host[0]} copy {copy.host[1] + 1}'s "
                           f"{copy.host[2]} face where that face lies inside {owner.id} copy {other.index + 1}: {what}. "
                           f"Should it be on the part's surface, or {owner.id} stand clear of it?", values)  # fmt: skip
            break
    return asked


def _check_hidden(spec: PartSpec, layout: Layout, asked: set[str]) -> None:
    """What stands on a face all within the others standing there (a pattern's copy among its others, or with other
    bodies), none of which holds it alone (:func:`_check_buried`): its own surface is nowhere on the part, lost in
    them (a fuzz's grid of nine cones on a block's side, 1.6 and 2 mm apart: the middle one's side was nowhere, and
    its size couldn't be measured: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-eighth part). Held by points
    within it, on a grid across the box round it, each within one of the others: one copy on another, the two at the
    same place, too, and what is all within one round body its box's corners stand out of. Asked about, with the
    values that put them there, unless ``asked`` already (by :func:`_check_buried`).

    So too a body at its own place all within the other bodies (a fuzz's cone within a block about the same point,
    nowhere on the part, its sizes not to be measured: step 4's seventy-eighth part), but where one of those has a cut
    in it, which may show it."""
    position = {item.id: n for n, item in enumerate(spec.items)}
    standing: dict[tuple[str, int, str], list[tuple[Item, Instance]]] = {}
    solid: list[tuple[Item, Instance]] = []
    for owner in spec.items:
        if SOLVE[owner.kind].solid and owner.id not in layout.unplaced:
            for inst in layout.instances.get(owner.id, []):
                if inst.lo is not None and inst.hi is not None and inst.local is None:
                    solid.append((owner, inst))
                    if inst.host is not None:
                        standing.setdefault(inst.host, []).append((owner, inst))
    cut_into = {inst.host[0] for item in spec.items if SOLVE[item.kind].cut
                for inst in layout.instances.get(item.id, []) if inst.host is not None}  # fmt: skip
    asked = set(asked)
    alone = [pair for pair in solid if pair[1].host is None]
    for there, those in [*((found, found) for found in standing.values()), (solid, alone)]:
        if len(there) < 2:
            continue
        boxes = _Boxes(there)
        for item, copy in those:
            if item.id in asked:
                continue
            assert copy.lo is not None and copy.hi is not None

            def holder(q: Vec, item: Item = item, copy: Instance = copy,
                       boxes: _Boxes = boxes) -> tuple[Item, Instance] | None:  # fmt: skip
                """What other standing there holds ``q``, if any."""
                return next(((o, c) for o, c in boxes.near(q)
                             if not (o.id == item.id and c.index == copy.index) and _inside_body(o, c, q, layout)),
                            None)  # fmt: skip

            lo, hi = copy.lo, copy.hi
            middle = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)
            if holder(middle) is None:
                continue  # its middle out of them all (copies apart): it shows
            axes = [[lo[k] + (hi[k] - lo[k]) * (0.5 + (i - 3) / 7.0 * (1.0 - 1e-6)) for i in range(7)] for k in range(3)]
            within = [(x, y, z) for x, y, z in itertools.product(*axes) if _inside_body(item, copy, (x, y, z), layout)]
            if len(within) < 8:
                continue
            held: set[tuple[str, int]] = set()
            for q in within:
                if (other := holder(q)) is None:
                    break
                held.add((other[0].id, other[1].index))
            else:

                def mine(q: Vec, item: Item = item, copy: Instance = copy) -> bool:
                    return _inside_body(item, copy, q, layout)

                def theirs(q: Vec, holder: Callable[[Vec], object] = holder) -> bool:
                    return holder(q) is not None

                if not _surface_held(mine, theirs, lo, hi, axes):
                    continue  # a rim of it out of them, between the grid's points (a dome wider than a rod round it)
                # Named by what holds it, not by all standing there (a dome's arc of six copies 90 degrees apart, its
                # first on its fifth, a tab beside them); a copy on another copy (two, at the same place), too.
                holders = {name for name, _ in held}
                if copy.host is None and holders & cut_into:
                    continue
                whom = " and ".join([*(["its other copies"] if item.id in holders else []),
                                     *sorted(holders - {item.id})])  # fmt: skip
                if len(held) == 1:  # one other: a round one its box's corners stand out of, or a copy on it
                    (name, index), = held
                    whom = f"{'its copy' if name == item.id else name + ' copy'} {index + 1}, which stands there too"
                    lost = "it would be lost in it"
                else:
                    whom, lost = f"{whom}, standing there too", "it would be lost in them"
                values = [*_item_values(item, *_outline_fields(item)), *_place_values(item)]
                if copy.host is None:
                    at_place = " and ".join(sorted(holders))
                    layout.problem("question", pointer("items", position[item.id]),
                                   f"{item.id} lies all within {at_place}: it would be lost in "
                                   f"{'it' if len(holders) == 1 else 'them'}, its own surface nowhere on the part. "
                                   "Should it be bigger, stand elsewhere, or be left out?", values)  # fmt: skip
                    asked.add(item.id)
                    continue
                layout.problem("question", pointer("items", position[item.id]),
                               f"{item.id} copy {copy.index + 1} stands on {copy.host[0]} copy {copy.host[1] + 1}'s "
                               f"{copy.host[2]} face all within {whom}: {lost}, its own surface nowhere on the part. "
                               "Should it stand clear, or be left out?", values)  # fmt: skip
                asked.add(item.id)


def _surface_held(inside: Callable[[Vec], bool], held: Callable[[Vec], bool], lo: Vec, hi: Vec,
                  axes: Sequence[Sequence[float]]) -> bool:  # fmt: skip
    """Whether each point just within the surface of what ``inside`` holds, along each line of the grid ``axes``
    across the box from ``lo`` to ``hi``, is within what ``held`` holds: found between a point of the line within it
    and the next out of it (or the box's side), to a ten-thousandth of their distance. What sticks out of the others
    between the grid's points (a dome's foot wider than a rod standing round it) is found so."""
    for k in range(3):
        a, b = (j for j in range(3) if j != k)
        for p in axes[a]:
            for r in axes[b]:

                def at(t: float, k: int = k, a: int = a, b: int = b, p: float = p, r: float = r) -> Vec:
                    q = [0.0, 0.0, 0.0]
                    q[k], q[a], q[b] = t, p, r
                    return (q[0], q[1], q[2])

                ts = [lo[k], *axes[k], hi[k]]
                flags = [False, *(inside(at(t)) for t in axes[k]), False]
                for i in range(len(ts) - 1):
                    if flags[i] == flags[i + 1]:
                        continue
                    t_in, t_out = (ts[i], ts[i + 1]) if flags[i] else (ts[i + 1], ts[i])
                    for _ in range(14):
                        middle = (t_in + t_out) / 2
                        if inside(at(middle)):
                            t_in = middle
                        else:
                            t_out = middle
                    if not held(at(t_in)):
                        return False
    return True


#: How far out of a cut's mouth, and past where a cut right through comes out, a body at its own place over it closes
#: it (mm).
_COVERS = 0.1


#: How far across a cut from its middle (parts of its half sizes) and along it what stands in it is looked for.
_STOOD_ACROSS = (0.0, 0.5, 0.97)
_STOOD_ALONG = 9


def _check_stood_in(spec: PartSpec, layout: Layout, position: Mapping[str, int]) -> None:
    """What stands on a face, made after a cut into another, where the cut is: its material in the cut (a ball half
    sunk into a rod's end over a cross hole), or over where the cut comes out (a post on a pocket's floor over a slot
    come up through it from below), fills it or closes it, and the cut isn't as deep as it says (a fuzz's, held by the
    judge alone: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part). Asked about, as a body at its own
    place there is (:func:`_check_filled`), with the values that put them there. Looked for at points through the cut,
    square to its face, its bore's or its box's upright."""
    from .items.checks._common import material_of_cut

    made: dict[str, int] = {}
    for k, item_id in enumerate(layout.order):
        made.setdefault(item_id, k)
    standing = [other for other in spec.items if isinstance(other.get("on"), On) and SOLVE[other.kind].solid
                and not SOLVE[other.kind].cut and other.id not in layout.unplaced]  # fmt: skip
    if not standing:
        return
    for item in spec.items:
        entry = SOLVE[item.kind]
        after = [other for other in standing if made.get(other.id, -1) > made.get(item.id, -1)]
        if not entry.cut or entry.lettered or item.id in layout.unplaced or not after:
            continue
        for cut in layout.instances.get(item.id, []):
            face = layout.faces.get(cut.host[:2], {}).get(cut.host[2]) if cut.host is not None else None
            axes = cut.face_axes or ("x", "y")
            parts = [q for q in entry.far_outline(item, layout, axes) if q.half[0] > EPS and q.half[1] > EPS]
            if cut.host is None or cut.direction is not None or cut.frame is not None:
                continue
            through = isinstance(item.get("depth"), Through | ThroughAll)
            depth = cut.depth if cut.depth is not None else size_or_none(item, "depth")
            if depth is None and through:
                depth = material_of_cut(item, layout) if isinstance(face, FlatFace) else getattr(face, "wall", None)
            if depth is None or not math.isfinite(depth) or depth <= EPS:
                continue
            across = [p for part in parts for p in _cut_across(item, cut, part, axes) or ()]
            depths = [depth * (k + 0.5) / _STOOD_ALONG for k in range(_STOOD_ALONG)]
            found = None
            for other in after:
                for inst in layout.instances.get(other.id, []):
                    if inst.host is not None and (inst.host[0] == item.id or inst.host == cut.host):
                        continue  # on its own floor; or on the same face, where what covers its mouth is said
                    if any(_inside_body(other, inst, _down(p, cut, t), layout) for t in depths for p in across):
                        found = (other, inst, "fills")
                    elif through and any(_inside_body(other, inst, _down(p, cut, depth + _COVERS), layout) for p in across):
                        found = (other, inst, "exit")
                    if found is not None:
                        break
                if found is not None:
                    break
            if found is None:
                continue
            owner, there, how = found
            values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                      *_item_values(owner, *_outline_fields(owner)), *_place_values(owner)]  # fmt: skip
            where = (f"stands where {item.id} copy {cut.index + 1} is cut, filling some of it" if how == "fills" else
                     f"stands over where {item.id} copy {cut.index + 1} comes out, closing it")  # fmt: skip
            layout.problem("question", pointer("items", position[item.id]),
                           f"{owner.id} copy {there.index + 1}, made after {item.id}, {where}: should {item.id} be made "
                           f"after it (and cut it too), or {owner.id} stand clear of it?", values)  # fmt: skip
            break


def size_or_none(item: Item, name: str) -> float | None:
    """A size of an item's own field (mm), or None where it has none."""
    value = item.get(name)
    return mm(value) if isinstance(value, Value) else None


def _cut_across(item: Item, cut: Instance, part: Part, axes: tuple[str, str]) -> list[Vec] | None:
    """Points across a cut's mouth, on the plane square to its way in through its point: a disc's, or a box's along
    its face's axes; None where they aren't known."""
    n = cut.normal
    if part.disc:
        k = min(range(3), key=lambda i: abs(n[i]))
        e1 = [(1.0 if i == k else 0.0) - n[k] * n[i] for i in range(3)]
        size = fs.hypot(*e1)
        u: Vec = (e1[0] / size, e1[1] / size, e1[2] / size)
        v: Vec = (n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0])
        spots = [(r * part.half[0] * c, r * part.half[0] * s) for r in _STOOD_ACROSS
                 for s, c in (fs.sincos(math.pi * j / 4) for j in range(8 if r else 1))]  # fmt: skip
    elif axes[0] != axes[1] and all(a in _INDEX for a in axes):
        u, v = _axis_vec(axes[0]), _axis_vec(axes[1])
        steps = [s * r for r in _STOOD_ACROSS for s in ((1.0, -1.0) if r else (1.0,))]
        spots = [(part.centre[0] + a * part.half[0], part.centre[1] + b * part.half[1]) for a in steps for b in steps]
        place = _place_of(item)
        if place is not None and place.turn is not None:  # from its face's first axis towards its second
            c, s = _turn(degrees(place.turn))
            spots = [(c * a - s * b, s * a + c * b) for a, b in spots]
    else:
        return None
    o = cut.origin
    return [(o[0] + a * u[0] + b * v[0], o[1] + a * u[1] + b * v[1], o[2] + a * u[2] + b * v[2]) for a, b in spots]


def _down(p: Vec, cut: Instance, t: float) -> Vec:
    """A point ``t`` along a cut's way in from one on its mouth's plane."""
    n = cut.normal
    return p[0] - t * n[0], p[1] - t * n[1], p[2] - t * n[2]


def _check_filled(spec: PartSpec, layout: Layout) -> None:
    """A body at its own place (schema 1.13), or what one with a second direction goes on into behind its face (schema
    1.14), where a cut is would fill it or close it: asked about, with the values that put them there.

    - Made after the cut, where the cut is (a rod crossing a plate made after the plate's hole, through the hole):
      the box round all it sweeps, from its point to its depth along its way (a cut through the material under a
      flat face, the face's depth below), as far across its way as its mouth reaches (:func:`_across`).
    - Made before it or after it, over its mouth, or over where a cut right through its body comes out (the rod
      crossing the plate made before the hole: the hole is cut through the plate's material only, the rod's above
      and below it left whole, a hollow sealed in it): :data:`_COVERS` out of either.

    A cut made after the body, where it is, cuts it too, as it should; a cut into the body's own face isn't closed by
    it.
    """
    position = {item.id: n for n, item in enumerate(spec.items)}
    made: dict[str, int] = {}
    for k, item_id in enumerate(layout.order):
        made.setdefault(item_id, k)
    # Bodies at their own place (schema 1.13), and what those with a second direction go on into behind their face
    # (schema 1.14).
    behind = {key[0] for key in layout.behind}
    owners = [owner for owner in spec.items if (isinstance(owner.get("at"), At) or owner.id in behind)
              and SOLVE[owner.kind].solid and owner.id not in layout.unplaced]  # fmt: skip
    if not owners:
        return
    for item in spec.items:
        if not SOLVE[item.kind].cut or item.id in layout.unplaced:
            continue
        for cut in layout.instances.get(item.id, []):
            others = [owner for owner in owners if cut.host is None or owner.id != cut.host[0]]
            after = [owner for owner in others if made.get(owner.id, -1) > made.get(item.id, -1)]
            found = _filling(item, cut, after, others, layout)
            if found is None:
                continue
            owner, other, how = found
            values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                      *_item_values(owner, *_outline_fields(owner)), *_place_values(owner)]  # fmt: skip
            if owner.get("second") is not None:
                values.append(owner.get("second"))
            values += _flatten(owner.get("start")) if owner.get("start") is not None else []
            where = "at its own place" if isinstance(owner.get("at"), At) else "going on behind its face"
            said = {
                "fills": f"{owner.id} copy {other.index + 1}, {where} and made after {item.id}, fills where "
                         f"{item.id} copy {cut.index + 1} is cut: should {item.id} be made after it (and cut it too), "
                         f"or {owner.id} stand clear of it?",
                "mouth": f"{owner.id} copy {other.index + 1}, {where}, covers the mouth of {item.id} copy "
                         f"{cut.index + 1}, closing it: should {owner.id} stand clear of it, or {item.id} be cut into "
                         f"{owner.id}'s own face?",
                "exit": f"{owner.id} copy {other.index + 1}, {where}, covers where {item.id} copy "
                        f"{cut.index + 1} comes out, closing it: should {owner.id} stand clear of it, or {item.id} go "
                        "through everything, made after it?",
            }[how]  # fmt: skip
            layout.problem("question", pointer("items", position[owner.id]), said, values)
            break


def _filling(item: Item, cut: Instance, after: Sequence[Item], owners: Sequence[Item],
             layout: Layout) -> tuple[Item, Instance, str] | None:  # fmt: skip
    """The first body at its own place that fills or closes a cut's copy (:func:`_check_filled`): made after it
    (``after``), where it is ("fills"); any of ``owners``, over its mouth ("mouth"), or over where it comes out
    through its body ("exit"). With that body's copy; None where none does, or where the cut is isn't known."""
    depth = cut_depth(item, cut, layout)
    face = layout.faces.get(cut.host[:2], {}).get(cut.host[2]) if cut.host is not None else None
    way = cut.direction if cut.direction is not None else cut.normal
    through = isinstance(end_of(item), ThroughAll) and not isinstance(end_of(item), (ThroughEverything, ThroughNext))
    if depth is None and isinstance(face, FlatFace):
        # Through the material under a flat face: its depth below, along the cut's way.
        square = abs(sum(way[k] * face.frame.n[k] for k in range(3)))
        depth = face.depth_below / square if square > EPS else None
    across = _across(item, cut, face, way, layout)
    out = cut.out  # a cut's second direction (schema 1.15): its mouth that far out of its face
    stretches: list[tuple[Sequence[Item], float, float, str]] = [(owners, -out - _COVERS, -out, "mouth")]
    if depth is not None:
        stretches.insert(0, (after, -out, depth, "fills"))
        if through:
            stretches.append((owners, depth, depth + _COVERS, "exit"))
    for which, start, stop, how in stretches:
        lo, hi = _swept_box(cut.origin, way, start, stop, across)
        for owner in which:
            for other in layout.instances.get(owner.id, []):
                # At its own place, all of it; with a second direction, what it goes on into behind its face.
                its_lo, its_hi = layout.behind.get((owner.id, other.index), (other.lo, other.hi))
                if its_lo is None or its_hi is None:
                    continue
                if all(its_hi[k] > lo[k] + EPS and its_lo[k] < hi[k] - EPS for k in range(3)):
                    return owner, other, how
    return None


def _across(item: Item, cut: Instance, face: Face | None, way: Vec, layout: Layout) -> list[float]:
    """How far a cut's mouth reaches across its way from its point, along each of the part's axes: the disc round it
    (as wide as its mouth's widest), or, where its face's two directions are known (a flat face's, turned with its
    item or not; a round side's, round it and along its axis) are known, the box round its outline there (turned in the
    face, or its own shape's, a hexagon's), whichever is less (generated part 634: a slot 16 mm long round a tube's
    side, its disc 8 mm in radius every way; 4263, 5912, 8372: a hexagonal pocket, one of an outline, letters turned,
    each its disc as wide as its box's corner)."""
    hole = layout.diameters.get(item.id)
    wide = hole / 2 if hole is not None else max(fs.hypot(abs(p.centre[0]) + p.half[0], abs(p.centre[1]) + p.half[1])
                                                 for p in _outline(item, layout, ("x", "y")))  # fmt: skip
    # For a unit way, how far its other two parts reach.
    found = [wide * fs.hypot(*(way[j] for j in range(3) if j != k)) for k in range(3)]
    directions: tuple[Vec, Vec] | None = None
    axes: tuple[str, str] | None = None
    if cut.direction is None and isinstance(face, FlatFace):
        directions, axes = (face.frame.u, face.frame.v), face.axes
    elif cut.direction is None and isinstance(face, SideFace) and face.local is None:
        # Round it and along its axis, named as the solver places a cut round a side by (its reference's first axis).
        along = _axis_vec(face.axis)
        n = cut.normal
        round_ = (along[1] * n[2] - along[2] * n[1], along[2] * n[0] - along[0] * n[2], along[0] * n[1] - along[1] * n[0])
        size = fs.hypot(*round_)
        if size > EPS:
            directions = ((round_[0] / size, round_[1] / size, round_[2] / size), along)
            axes = _round_outline_axes(item, face)
    if directions is None or axes is None:
        return found
    shape = turned_outline(item, layout, axes)
    if shape is not None:  # turned in its face, or of its own outline (a hexagon): the box round that, about its point
        (l1, l2), (u1, u2) = shape.box()
        h1, h2 = max(-l1, u1), max(-l2, u2)
    else:
        h1, h2 = bbox(_outline(item, layout, axes))
    d1, d2 = directions
    return [min(found[k], abs(d1[k]) * h1 + abs(d2[k]) * h2) for k in range(3)]


def _swept_box(origin: Vec, way: Vec, start: float, stop: float, across: Sequence[float]) -> tuple[Vec, Vec]:
    """The box round a cut's mouth reaching ``across`` its way (along each of the part's axes), carried from ``start``
    to ``stop`` into the part from ``origin`` along the unit ``way`` (which points out of the face)."""
    a = tuple(origin[k] - start * way[k] for k in range(3))
    b = tuple(origin[k] - stop * way[k] for k in range(3))
    lo = tuple(min(a[k], b[k]) - across[k] for k in range(3))
    hi = tuple(max(a[k], b[k]) + across[k] for k in range(3))
    return (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])


def _check_closed_swept(item: Item, cut: Instance, owners: Sequence[Item], layout: Layout, position: int,
                        how: str, past: float = 0.0) -> None:  # fmt: skip
    """A cut through everything from a curved face, or a turned or leaning item's, or through the next face from a
    turned or leaning item's (:func:`_check_closed`): a body made after it whose box meets the box round all the cut
    sweeps, from its point to its depth along its way (and ``past`` it), as wide as its mouth's widest every way
    square to it, is asked about."""
    assert cut.depth is not None
    hole = layout.diameters.get(item.id)
    wide = hole / 2 if hole is not None else max(fs.hypot(abs(p.centre[0]) + p.half[0], abs(p.centre[1]) + p.half[1])
                                                 for p in _outline(item, layout, ("x", "y")))  # fmt: skip
    end = tuple(cut.origin[k] - (cut.depth + past) * cut.normal[k] for k in range(3))
    # Its mouth's widest, a disc square to its way, reaches along each axis as far as that axis leans off its way.
    across = tuple(wide * fs.hypot(cut.normal[(k + 1) % 3], cut.normal[(k + 2) % 3]) for k in range(3))
    lo = tuple(min(cut.origin[k], end[k]) - across[k] for k in range(3))
    hi = tuple(max(cut.origin[k], end[k]) + across[k] for k in range(3))
    for owner in owners:
        for other in layout.instances.get(owner.id, []):
            if other.lo is None or other.hi is None:
                continue
            if any(other.hi[k] <= lo[k] + EPS or other.lo[k] >= hi[k] - EPS for k in range(3)):
                continue
            values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                      *_item_values(owner, *_outline_fields(owner)), *_place_values(owner)]  # fmt: skip
            layout.problem("question", pointer("items", position),
                           f"{item.id} copy {cut.index + 1} {how}, and {owner.id} copy {other.index + 1}, made after "
                           f"it, stands in its way: should {owner.id} be cut through too (made first), or {item.id} "
                           "stop short of it?", values)  # fmt: skip
            return


def _in_its_way(outline: Sequence[Part], mouth_turned: Shape | None, cut: Instance, face: FlatFace, owner: Item,
                other: Instance, layout: Layout) -> bool:  # fmt: skip
    """Whether a body's copy is over a cut's mouth seen along the cut's axis (:func:`_check_closed`): standing upright
    on a face parallel to the cut's, by its foot against the mouth's outline; else by its box against the box round
    the mouth (round its turned outline however it is turned)."""
    host = layout.faces.get(other.host[:2], {}).get(other.host[2]) if other.host is not None else None
    n = face.frame.n
    if (isinstance(host, FlatFace) and other.direction is None and other.local is None and host.local is None
            and abs(abs(sum(host.frame.n[k] * n[k] for k in range(3))) - 1.0) <= EPS):  # fmt: skip
        mouth = _in_plane(face, cut.origin, outline)
        over = _in_plane(host, other.origin, _outline(owner, layout, host.axes))
        over_turned = turned_outline(owner, layout, host.axes)
        if mouth_turned is None and over_turned is None:
            return any(_meet(m, o, host.axes, face.axes) for m in mouth for o in over)
        near = _seen(mouth, mouth_turned, cut.origin, face.axes, face.axes)
        far = _seen(over, over_turned, other.origin, host.axes, face.axes)
        return any(shapes_overlap(a, b) for a in near for b in far)
    assert other.lo is not None and other.hi is not None
    turned = mouth_turned is not None
    reach = max(fs.hypot(abs(p.centre[0]) + p.half[0], abs(p.centre[1]) + p.half[1]) for p in outline) if turned else 0.0
    for j, a in enumerate(face.axes):
        k = _INDEX[a]
        low = cut.origin[k] + (-reach if turned else min(p.centre[j] - p.half[j] for p in outline))
        high = cut.origin[k] + (reach if turned else max(p.centre[j] + p.half[j] for p in outline))
        if other.hi[k] <= low + EPS or other.lo[k] >= high - EPS:
            return False
    return True


def _check_dome_exit(item: Item, cut: Instance, ball: BallFace, standing: Mapping[tuple[str, int, str], list[Instance]],
                     layout: Layout, position: int) -> None:  # fmt: skip
    """Right through a dome standing on nothing (revision 28, step 4), a hole comes out of its flat face round its
    centre, its axis running through that centre at its latitude: as far round it as ``r / sin(latitude)`` (the
    ellipse it comes out in, its longer axis down the slope). Not under what stands on that face there: asked about,
    as on any face across (:func:`_check_exits`)."""
    if cut.host is None or ball.inner > 0.0:  # hollowed: into its hollow
        return
    if not (ball.dome or ball.seated):
        _check_whole_ball_exit(item, cut, ball, standing.get(cut.host, []), layout, position)
        return
    if ball.standing:  # a dome or a ball standing on a face: out of what it stands on (revision 28, step 4)
        _check_standing_dome_exit(item, cut, standing, layout, position)
        return
    host, index, _ = cut.host
    far = (host, index, "-end")
    flat = layout.faces.get((host, index), {}).get("-end")
    if not isinstance(flat, FlatFace) or far not in standing:
        return
    up = ball.frame.n
    sine = abs(sum(cut.normal[k] * up[k] for k in range(3)))
    if sine <= EPS:
        return
    radius = layout.diameters.get(item.id, 0.0) / 2 / sine
    out = (disc(radius),)
    for there in standing[far]:
        stood = layout.items[there.item]
        over = _in_plane(flat, there.origin, _outline(stood, layout, flat.axes))
        if not any(_meet(m, o, flat.axes, flat.axes) for m in _in_plane(flat, flat.centre, out) for o in over):
            continue
        values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                  *_item_values(stood, *_outline_fields(stood)), *_place_values(stood)]  # fmt: skip
        layout.problem("question", pointer("items", position),
                       f"{item.id} copy {cut.index + 1} goes right through {host} and comes out of its flat face under "
                       f"{stood.id} copy {there.index + 1}: should it go on through {stood.id}, or stop?", values)  # fmt: skip
        return


def _check_whole_ball_exit(item: Item, cut: Instance, ball: BallFace, stood: Sequence[Instance], layout: Layout,
                           position: int) -> None:  # fmt: skip
    """Right through a whole ball (revision 28, step 4), a hole comes out of its surface across from its point, along
    its axis through its centre: over the cap its mouth's is, about the point across. Not under what stands on its
    surface there: asked about, as on any face across (:func:`_check_exits`; V2-stage4b-0c.md 3.5, revision 28, step
    4's fifty-fifth part: a hole right through a ball, a boss over where it comes out, was built ending in it)."""
    mine = _reach_there(item, cut, ball, layout)
    for there in stood:
        owner = layout.items[there.item]
        theirs = _reach_there(owner, there, ball, layout)
        cos_apart = min(1.0, max(-1.0, -sum(cut.normal[k] * there.normal[k] for k in range(3))))
        caps = sum(fs.asin(min(r / ball.radius, 1.0)) for r in (mine, theirs))
        if fs.acos(cos_apart) >= caps - EPS / ball.radius:
            continue
        values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                  *_item_values(owner, *_outline_fields(owner)), *_place_values(owner)]  # fmt: skip
        layout.problem("question", pointer("items", position),
                       f"{item.id} copy {cut.index + 1} goes right through {cut.host[0] if cut.host else ''} and comes "
                       f"out under {owner.id} copy {there.index + 1} on its surface: should it go on through "
                       f"{owner.id}, or stop?", values)  # fmt: skip
        return


def _check_cone_exit(item: Item, cut: Instance, cone: ConeFace, standing: Mapping[tuple[str, int, str], list[Instance]],
                     layout: Layout, position: int) -> None:  # fmt: skip
    """Right through a cone's side (revision 28, step 4), a hole's tool reaching past a free end comes out of it there:
    where it crosses that end's plane, within ``r / |sin|`` of where its axis does (``sin`` the sine of the cone's half
    angle, its way in to the plane). Not under what stands on that end there: asked about, as on any face across
    (:func:`_check_exits`). On a cone moved with what it stands on, under anything standing on that end. Hollowed, it
    goes into its hollow, not out of an end (generated part 8375: a hole right through a sealed cone's side into its
    hollow, asked about as coming out of its base under a tab)."""
    if cut.host is None or cut.depth is None or cone.hollow is not None:
        return
    if _cone_far_exit(item, cut, cone, standing.get(cut.host, []), layout, position):
        return
    host, index, _ = cut.host
    radius = layout.diameters.get(item.id, 0.0) / 2
    frame = cone.frame
    way = (-cut.normal[0], -cut.normal[1], -cut.normal[2])
    sine = sum(way[k] * frame.n[k] for k in range(3))
    if abs(sine) <= EPS:
        return
    height = sum((cut.origin[k] - frame.origin[k]) * frame.n[k] for k in range(3))
    _, low, high = cone.through(height - cone.length / 2, radius)
    for name, plane, crosses in ((cone.ends[0], 0.0, low < EPS and cone.joined != "start"),
                                 (cone.ends[1], cone.length, high > cone.length - EPS and cone.joined != "end")):  # fmt: skip
        flat = layout.faces.get((host, index), {}).get(name)
        if not crosses or not isinstance(flat, FlatFace):
            continue
        t = (plane - height) / sine
        centre = (cut.origin[0] + way[0] * t, cut.origin[1] + way[1] * t, cut.origin[2] + way[2] * t)
        out = (disc(radius / abs(sine)),)
        for there in standing.get((host, index, name), []):
            stood = layout.items[there.item]
            if cone.local is None and flat.local is None:
                over = _in_plane(flat, there.origin, _outline(stood, layout, flat.axes))
                if not any(_meet(m, o, flat.axes, flat.axes) for m in _in_plane(flat, centre, out) for o in over):
                    continue
            values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                      *_item_values(stood, *_outline_fields(stood)), *_place_values(stood)]  # fmt: skip
            layout.problem("question", pointer("items", position),
                           f"{item.id} copy {cut.index + 1} goes right through {host}'s side and comes out of its "
                           f"{name} under {stood.id} copy {there.index + 1}: should it go on through {stood.id}, or "
                           "stop?", values)  # fmt: skip
            return
    if (cone.joined == "start" and low < EPS) or (cone.joined == "end" and high > cone.length - EPS):
        # On through the end it stands on and what it stands on (revision 28, step 4): out of that's face across.
        _check_standing_dome_exit(item, cut, standing, layout, position)


def _cone_exit_at(item: Item, cut: Instance, cone: ConeFace, layout: Layout,
                  ) -> tuple[tuple[float, float, float], float] | None:  # fmt: skip
    """Where a cut right through a cone's side comes out of its far side, and how far its mouth there reaches about
    that point (:func:`_cone_far_exit`). None where it comes out of an end first, or isn't held so."""
    k = cone.slope
    if cone.local is not None or cut.local is not None or k * k >= 1.0:
        return None
    frame = cone.frame
    off = tuple(cut.origin[i] - frame.origin[i] for i in range(3))
    z0 = sum(off[i] * frame.n[i] for i in range(3))
    radial = tuple(off[i] - z0 * frame.n[i] for i in range(3))
    rho = fs.hypot(*radial)
    if rho <= EPS:
        return None
    out = tuple(radial[i] / rho for i in range(3))
    q = math.sqrt(1.0 + k * k)
    c, s = 1.0 / q, k / q  # the way in: -c out along the radius, s along the axis
    t = 2.0 * rho * q / (1.0 - k * k)
    x, z = rho - c * t, z0 + s * t
    if not EPS < z < cone.length - EPS:
        return None  # out of an end first (_check_cone_exit)
    exit_at = (frame.origin[0] + z * frame.n[0] + x * out[0], frame.origin[1] + z * frame.n[1] + x * out[1],
               frame.origin[2] + z * frame.n[2] + x * out[2])  # fmt: skip
    return exit_at, _reach_there(item, cut, cone, layout) * q * q / (1.0 - k * k)


def _cone_far_exit(item: Item, cut: Instance, cone: ConeFace, stood: Sequence[Instance], layout: Layout,
                   position: int) -> bool:  # fmt: skip
    """Right through a cone's side (revision 28, step 4), a hole's axis comes out of its far side, in the plane through
    its point and the cone's axis, ``2 rho q / (1 - k^2)`` in (:meth:`~forge_spec.geometry.ConeFace.through`), its
    mouth there drawn out to ``r q^2 / (1 - k^2)`` by how slant the far side is to it. Not under what stands on the
    side there: asked about, as on any face across (:func:`_check_exits`; V2-stage4b-0c.md 3.5, revision 28, step 4's
    fifty-fifth part: a hole right through a cone, coming out under a boss on its far side, its depth's check
    inconclusive). True where it is asked about."""
    found = _cone_exit_at(item, cut, cone, layout)
    if found is None:
        return False
    exit_at, mine = found
    for there in stood:
        owner = layout.items[there.item]
        theirs = _reach_there(owner, there, cone, layout)
        if fs.hypot(*(exit_at[i] - there.origin[i] for i in range(3))) >= mine + theirs - EPS:
            continue
        values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                  *_item_values(owner, *_outline_fields(owner)), *_place_values(owner)]  # fmt: skip
        layout.problem("question", pointer("items", position),
                       f"{item.id} copy {cut.index + 1} goes right through {cut.host[0] if cut.host else ''}'s side "
                       f"and comes out across it under {owner.id} copy {there.index + 1}: should it go on through "
                       f"{owner.id}, or stop?", values)  # fmt: skip
        return True
    return False


def _check_standing_dome_exit(item: Item, cut: Instance, standing: Mapping[tuple[str, int, str], list[Instance]],
                              layout: Layout, position: int) -> None:  # fmt: skip
    """Right through a dome or a ball standing on a flat face and on through what it stands on (revision 28, step 4),
    a hole comes out of that's face across, where its axis does, within ``r / sin(latitude)`` of it (its circle drawn
    out along its lean; a ball's lower half out of a face thinner than its radius there too). Not under what stands
    there: asked about, as on any face across (:func:`_check_exits`)."""
    assert cut.host is not None
    stands = layout.instances.get(cut.host[0], [])
    dome = stands[cut.host[1]] if cut.host[1] < len(stands) else None
    base = _host_face(dome, layout) if dome is not None else None
    if dome is None or dome.host is None or not isinstance(base, FlatFace) or base.name not in _ACROSS:
        return
    far_key = (dome.host[0], dome.host[1], _ACROSS[base.name])
    far = layout.faces.get(far_key[:2], {}).get(far_key[2])
    if not isinstance(far, FlatFace) or far.local is not None or far_key not in standing:
        return
    big_n, n = far.frame.n, cut.normal
    sine = abs(sum(n[k] * big_n[k] for k in range(3)))
    if sine <= EPS:
        return
    t = sum((cut.origin[k] - far.centre[k]) * big_n[k] for k in range(3)) / sum(n[k] * big_n[k] for k in range(3))
    out_at = (cut.origin[0] - t * n[0], cut.origin[1] - t * n[1], cut.origin[2] - t * n[2])
    out = (disc(layout.diameters.get(item.id, 0.0) / 2 / sine),)
    for there in standing[far_key]:
        stood = layout.items[there.item]
        over = _in_plane(far, there.origin, _outline(stood, layout, far.axes))
        if not any(_meet(m, o, far.axes, far.axes) for m in _in_plane(far, out_at, out) for o in over):
            continue
        values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                  *_item_values(stood, *_outline_fields(stood)), *_place_values(stood)]  # fmt: skip
        layout.problem("question", pointer("items", position),
                       f"{item.id} copy {cut.index + 1} goes right through {cut.host[0]} and what it stands on, and "
                       f"comes out under {stood.id} copy {there.index + 1} on {far_key[2]}: should it go on through "
                       f"{stood.id}, or stop?", values)  # fmt: skip
        return


def _check_side_exit(item: Item, cut: Instance, face: SideFace, stood: Sequence[Instance], layout: Layout,
                     position: int) -> None:  # fmt: skip
    """Right through a rod from its side, a cut comes out across it, half a turn round from where it goes in and as far
    along it: not under what stands there (a fuzz's post on a rod's side over where a hole right through it came out,
    built closing it: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fourth part). Asked about, as on any face
    across (:func:`_check_exits`); each held as it covers the side unrolled flat, round it and along it."""
    if face.local is not None or cut.local is not None or cut.direction is not None:
        return
    frame, r = face.frame, face.radius

    def where(p: Vec) -> tuple[float, float]:
        du, dv, dn = frame.across((p[0] - frame.origin[0], p[1] - frame.origin[1], p[2] - frame.origin[2]))
        return fs.atan2(dv, du), dn

    def covers(parts: Sequence[Part]) -> tuple[float, float]:
        h1, h2 = bbox(parts) if parts else (0.0, 0.0)
        return r * fs.asin(min(1.0, h1 / r)), h2

    angle, along = where(cut.origin)
    mine = covers(SOLVE[item.kind].far_outline(item, layout, _round_outline_axes(item, face)))
    for there in stood:
        owner = layout.items[there.item]
        theirs = covers(_outline(owner, layout, there.face_axes or _round_outline_axes(owner, face)))
        at, on = where(there.origin)
        if (abs(math.remainder(at - angle - math.pi, 2 * math.pi)) * r >= mine[0] + theirs[0] - EPS
                or abs(on - along) >= mine[1] + theirs[1] - EPS):  # fmt: skip
            continue
        values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                  *_item_values(owner, *_outline_fields(owner)), *_place_values(owner)]  # fmt: skip
        layout.problem("question", pointer("items", position),
                       f"{item.id} copy {cut.index + 1} goes right through {cut.host[0] if cut.host else ''} and comes "
                       f"out across its side under {owner.id} copy {there.index + 1}: should it go on through "
                       f"{owner.id}, or stop?", values)  # fmt: skip
        return


def _ball_exit_at(item: Item, cut: Instance, face: FlatFace, ball: BallFace, layout: Layout,
                  ) -> tuple[tuple[float, float, float], float] | None:  # fmt: skip
    """Where a cut right through a dome from its flat face comes out of its surface (where its axis does), and how far
    its mouth there reaches about that point: its outline's farthest drawn out by how slant the surface is to it
    (:func:`_check_ball_exit`). None where it isn't held so (moved, or leaning)."""
    if face.local is not None or ball.local is not None or cut.local is not None or cut.direction is not None:
        return None
    o, n, c = cut.origin, cut.normal, ball.centre
    d = (o[0] - c[0], o[1] - c[1], o[2] - c[2])
    b = d[0] * n[0] + d[1] * n[1] + d[2] * n[2]
    disc = b * b - (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - ball.radius * ball.radius)
    if disc < 0.0:
        return None
    t = b + math.sqrt(disc)  # in along -n, to where it leaves the ball
    out = (o[0] - t * n[0], o[1] - t * n[1], o[2] - t * n[2])
    slant = abs(sum((out[k] - c[k]) * n[k] for k in range(3))) / ball.radius
    parts = SOLVE[item.kind].far_outline(item, layout, face.axes)
    return out, max((fs.hypot(*p.centre) + max(p.half) for p in parts), default=0.0) / max(slant, 1e-6)


def curved_exits(spec: PartSpec, layout: Layout, host: tuple[str, int, str],
                 ) -> list[tuple[Item, Instance, tuple[float, float, float], float]]:  # fmt: skip
    """Where cuts into a ball or a cone come out on its surface (its side), as :func:`_check_exits` holds them:
    through a dome from its flat face (:func:`_ball_exit_at`), through a whole ball from its surface across from its
    point (:func:`_check_whole_ball_exit`), through a cone's side out of its far side (:func:`_cone_exit_at`); each
    with where it comes out and how far its mouth there reaches about it. Through it (all, or everything, or to the
    next face), or deep enough that its axis comes out (a fuzz's hole right through a dome from its flat face, coming
    out by another's rim, rounded: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-seventh part)."""
    faces = layout.faces.get(host[:2], {})
    here = faces.get(host[2])
    if not isinstance(here, (BallFace, ConeFace)) or host[0] in layout.shells:
        return []
    found: list[tuple[Item, Instance, tuple[float, float, float], float]] = []
    for item in spec.items:
        entry = SOLVE[item.kind]
        if not entry.cut or entry.lettered or item.id in layout.unplaced:
            continue
        end = end_of(item)
        through = isinstance(end, (ThroughAll, ThroughEverything))
        for cut in layout.instances.get(item.id, []):
            if cut.host is None or cut.host[:2] != host[:2]:
                continue
            face = faces.get(cut.host[2])
            at: tuple[tuple[float, float, float], float] | None = None
            if isinstance(here, BallFace) and isinstance(face, FlatFace):
                at = _ball_exit_at(item, cut, face, here, layout)
            elif (cut.host == host and isinstance(here, BallFace) and not (here.dome or here.seated)
                  and here.inner <= 0.0):  # fmt: skip
                c, r, n = here.centre, here.radius, cut.normal
                at = (c[0] - r * n[0], c[1] - r * n[1], c[2] - r * n[2]), _reach_there(item, cut, here, layout)
            elif cut.host == host and isinstance(here, ConeFace) and here.hollow is None:
                at = _cone_exit_at(item, cut, here, layout)
            if at is None:
                continue
            length = cut.depth if cut.depth is not None else (mm(end.depth) if isinstance(end, Blind) else None)
            if through or (length is not None and length >= fs.dist(at[0], cut.origin) - EPS):
                found.append((item, cut, *at))
    return found


def _check_ball_exit(item: Item, cut: Instance, face: FlatFace, ball: BallFace, stood: Sequence[Instance],
                     layout: Layout, position: int) -> None:  # fmt: skip
    """Right through a dome from its flat face, a cut comes out of its surface where its axis does, its mouth there
    its outline drawn out by how slant the surface is to it: not under what stands there (a fuzz's dome near a dome's
    top, over a hole right through it from its flat face, built closing it: V2-stage4b-0c.md 3.5, revision 28, step
    4's fifty-fourth part). Asked about, as on any face across (:func:`_check_exits`). Held as the circle round each
    one's outline, at its point."""
    found = _ball_exit_at(item, cut, face, ball, layout)
    if found is None:
        return
    out, mouth = found
    for there in stood:  # where each stands on the part (moved there from the ball's pole)
        owner = layout.items[there.item]
        foot = max((fs.hypot(*p.centre) + max(p.half) for p in _outline(owner, layout, face.axes)), default=0.0)
        if fs.dist(out, there.origin) >= foot + mouth - EPS:
            continue
        values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                  *_item_values(owner, *_outline_fields(owner)), *_place_values(owner)]  # fmt: skip
        layout.problem("question", pointer("items", position),
                       f"{item.id} copy {cut.index + 1} goes right through {cut.host[0] if cut.host else ''} and comes "
                       f"out under {owner.id} copy {there.index + 1} on its surface: should it go on through "
                       f"{owner.id}, or stop?", values)  # fmt: skip
        return


def _check_exits(spec: PartSpec, layout: Layout) -> None:
    """A cut right through its body comes out on the face across from it: not under something standing there.

    Through is through the body it is cut into; what stands on the far face
    over its mouth would close it, the cut ending in that item, which isn't
    through (a hole drilled up through a plate under a boss): asked about,
    with the values that put them there. Inside a tube's bore it comes out
    into the bore, which is open. Through a hollowed body's wall, it comes
    out on the wall's inner face, under what stands there in the hollow (a
    drain hole under a boss on a pot's inside floor).
    """
    position = {item.id: n for n, item in enumerate(spec.items)}
    standing: dict[tuple[str, int, str], list[Instance]] = {}
    for item in spec.items:
        if SOLVE[item.kind].solid and item.id not in layout.unplaced:
            for inst in layout.instances.get(item.id, []):
                if inst.host is not None:
                    standing.setdefault(inst.host, []).append(inst)
    for item in spec.items:
        if (
            not SOLVE[item.kind].cut
            or not isinstance(end_of(item), ThroughAll)  # through everything cuts on through what stands there
            or isinstance(end_of(item), ThroughNext)  # so does one through the next face: the shape says how far
            or item.id in layout.unplaced
        ):
            continue
        for cut in layout.instances.get(item.id, []):
            if cut.host is None:
                continue
            host, index, face_name = cut.host
            ball = layout.faces.get((host, index), {}).get(face_name)
            if isinstance(ball, BallFace):
                _check_dome_exit(item, cut, ball, standing, layout, position[item.id])
                continue
            if isinstance(ball, ConeFace):
                _check_cone_exit(item, cut, ball, standing, layout, position[item.id])
                continue
            if isinstance(ball, SideFace) and ball.half is not None and ball.local is None and cut.depth is not None:
                # Right through a tab's round end on down the tab (revision 28, step 4's nineteenth part), past its
                # foot's plane: out of what the tab stands on's face across, not under what stands there.
                frame = ball.frame
                (cm, sm) = _turn(ball.middle)
                facing = tuple(cm * frame.u[k] + sm * frame.v[k] for k in range(3))
                c = sum(cut.normal[k] * facing[k] for k in range(3))
                if c > EPS and cut.depth > (ball.behind + ball.radius * c) / c + EPS:
                    _check_standing_dome_exit(item, cut, standing, layout, position[item.id])
                    continue
            owner_kind = layout.kinds.get(host) or (layout.items[host].kind if host in layout.items else "")
            if (isinstance(ball, SideFace) and ball.half is None and ball.outward and cut.host in standing
                    and host not in layout.shells and owner_kind and not SOLVE[owner_kind].bored):  # fmt: skip
                _check_side_exit(item, cut, ball, standing[cut.host], layout, position[item.id])
                continue
            out = _out_of_its_host(item, cut, layout)
            if out is not None:
                # Through a standing item's far face and on through what it stands on (a leaning one's too: V2-stage4b-0c.md
                # 3.5, revision 26, item 5), it comes out of its host's face across: not under what stands there.
                out_key, out_face, section = out
                for there in standing.get(out_key, []):
                    stood = layout.items[there.item]
                    covers = _seen(_in_plane(out_face, there.origin, _outline(stood, layout, out_face.axes)),
                                   turned_outline(stood, layout, out_face.axes), there.origin, out_face.axes,
                                   out_face.axes)  # fmt: skip
                    if not any(shapes_overlap(a, b) for a in section for b in covers):
                        continue
                    values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                              *_item_values(stood, *_outline_fields(stood)), *_place_values(stood)]  # fmt: skip
                    layout.problem("question", pointer("items", position[item.id]),
                                   f"{item.id} copy {cut.index + 1} goes right through {host} and what it stands on, "
                                   f"and comes out under {stood.id} copy {there.index + 1} on {out_key[2]}: should it "
                                   f"go on through {stood.id}, or stop?", values)  # fmt: skip
                    break
                continue
            faces = layout.faces.get((host, index), {})
            surface = faces.get("surface")
            if (isinstance(surface, BallFace) and isinstance(ball, FlatFace) and (host, index, "surface") in standing
                    and host not in layout.shells):  # fmt: skip
                _check_ball_exit(item, cut, ball, surface, standing[(host, index, "surface")], layout,
                                 position[item.id])  # fmt: skip
                continue
            # Through a hollowed body's wall it comes out on the wall's other face: its inner face from outside, the
            # outside from within.
            inner = f"inner {face_name}"
            if face_name.startswith("inner "):
                far = (host, index, face_name.removeprefix("inner "))
            elif isinstance(faces.get(inner), FlatFace):
                far = (host, index, inner)
            elif face_name in _ACROSS:
                far = (host, index, _ACROSS[face_name])
            else:
                continue
            near, back = faces.get(face_name), faces.get(far[2])
            near_face = None if near is None else _upright(near)
            far_face = None if back is None else _upright(back)
            if (
                not (isinstance(near_face, FlatFace) and isinstance(far_face, FlatFace))
                or far not in standing
            ):
                continue
            # On a turned item's faces, everything is held to it upright (its faces, and what is on them, alike).
            cut = cut.local or cut
            # It comes out on the far face only where the material under its face is the body's whole thickness
            # (into a hollowed body it comes out into the hollow, short of it).
            normal = near_face.frame.n
            across = abs(
                sum(
                    (a - b) * d
                    for a, b, d in zip(
                        far_face.centre, near_face.centre, normal, strict=True
                    )
                )
            )
            if (
                near_face.depth_model is not None
                or abs(near_face.depth_below - across) > EPS
            ):
                continue
            mouth = _in_plane(
                near_face, cut.origin, _outline(item, layout, near_face.axes)
            )
            mouth_turned = turned_outline(item, layout, near_face.axes)
            # Leaning, it comes out where its axis meets the far face: across / cos(tilt) along it.
            out_at = cut.origin
            if cut.direction is not None:
                square = sum(cut.direction[k] * normal[k] for k in range(3))
                out_at = tuple(cut.origin[k] - across / square * cut.direction[k] for k in range(3))  # type: ignore[assignment]
            for other in standing[far]:
                other = other.local or other
                owner = layout.items[other.item]
                over = _in_plane(
                    far_face, other.origin, _outline(owner, layout, far_face.axes)
                )
                over_turned = turned_outline(owner, layout, far_face.axes)
                if mouth_turned is None and over_turned is None:
                    met = any(
                        _meet(m, o, far_face.axes, near_face.axes)
                        for m in mouth
                        for o in over
                    )
                else:
                    near_shapes = _seen(
                        mouth, mouth_turned, out_at, near_face.axes, near_face.axes
                    )
                    far_shapes = _seen(
                        over, over_turned, other.origin, far_face.axes, near_face.axes
                    )
                    met = any(
                        shapes_overlap(a, b) for a in near_shapes for b in far_shapes
                    )
                if not met:
                    continue
                if SOLVE[owner.kind].bored and _inside_bore(
                    mouth,
                    near_face.axes,
                    other,
                    far_face,
                    owner,
                    mouth_turned,
                    out_at,
                ):
                    continue
                values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                          *_item_values(owner, *_outline_fields(owner)), *_place_values(owner)]  # fmt: skip
                layout.problem("question", pointer("items", position[item.id]),
                               f"{item.id} copy {cut.index + 1} goes right through {host} and comes out under "
                               f"{owner.id} copy {other.index + 1} on {far[2]}: should it go on through {owner.id}, "
                               "or stop?", values)  # fmt: skip
                break


def _check_into_hollows(spec: PartSpec, layout: Layout) -> None:
    """A cut right through a hollowed body's wall comes out into the hollow all across its mouth (frame.md, "A hollowed
    body's face"; shell.md).

    The material under a closed face of a hollowed body is its wall: a cut
    right through goes through the wall and comes out on the wall's inner
    face. Where its mouth runs past the hollow's edge it is over more than
    the wall there (a side wall under a floor's rim, a floor's edge beside a
    side wall's foot): it would stop in the wall there, or, through the most
    under its mouth, go on through all of it. Neither is plainly what was
    meant: asked about, with the values that put it there. Round a hollowed
    cylinder's side, it comes out into the hollow only between the hollow's
    ends.
    """
    position = {item.id: n for n, item in enumerate(spec.items)}
    for item in spec.items:
        if (
            not SOLVE[item.kind].cut
            or type(end_of(item)) is not ThroughAll  # through the next face, or everything: as the shape says
            or item.id in layout.unplaced
        ):
            continue
        for cut in layout.instances.get(item.id, []):
            if cut.host is None:
                continue
            host, index, face_name = cut.host
            faces = layout.faces.get((host, index), {})
            near, inner = faces.get(face_name), faces.get(f"inner {face_name}") or layout.insides.get(cut.host)
            mine = cut.local or cut  # on a turned body, everything held to it upright
            placed = _place_values(item)
            if isinstance(near, SideFace) and isinstance(inner, SideFace):
                k = _INDEX[inner.axis]
                # How far it reaches along the axis (a slot's half length; its corners' reach is farther, round it).
                outline = _outline(item, layout, _round_outline_axes(item, near))
                half = bbox(outline)[1] if outline else 0.0
                lo, hi = inner.start[k], inner.start[k] + inner.length
                if lo - EPS <= mine.origin[k] - half and mine.origin[k] + half <= hi + EPS:
                    continue
                where = _place_of(item)  # where along it, not round it
                placed = [] if where is None else [p.distance for a, p in where.axes.items() if a == inner.axis]
            elif isinstance(near, FlatFace) and isinstance(inner, FlatFace):
                near_face, inner_face = near.upright(), inner.upright()
                if inner_face.axes != near_face.axes:
                    continue
                parts = _outline(item, layout, near_face.axes)
                turned = turned_outline(item, layout, near_face.axes)
                normal = near_face.frame.n
                out_at = mine.origin
                if mine.direction is not None:  # leaning, it comes out where its axis meets the inner face
                    across = abs(sum((a - b) * d for a, b, d in zip(inner_face.centre, near_face.centre, normal,
                                                                    strict=True)))  # fmt: skip
                    square = sum(mine.direction[j] * normal[j] for j in range(3))
                    out_at = tuple(mine.origin[j] - across / square * mine.direction[j] for j in range(3))  # type: ignore[assignment]
                if inner_face.holds(turned if turned is not None else parts, inner_face.frame.on(out_at), cut=True):
                    continue
            else:
                continue
            values = [*_item_values(item, *_outline_fields(item)), *placed, *layout.values_of(near.depth_sources),
                      *layout.values_of(inner.sources)]  # fmt: skip
            layout.problem("question", pointer("items", position[item.id]),
                           f"{item.id} copy {cut.index + 1} goes right through {host}'s {face_name} wall but runs past "
                           "the edge of the hollow behind it: there it would end in the wall, not come out. Should it "
                           "lie wholly over the hollow, or stop short?", values)  # fmt: skip
            break


def _seen(parts: list[tuple[Part, dict[str, float]]], turned: Shape | None, origin: Vec, axes: tuple[str, str],
          seen_axes: tuple[str, str]) -> list[Shape]:  # fmt: skip
    """An outline on a face, in the part's coordinates along the two axes ``seen_axes`` names (the same two as ``axes``,
    in either order): its turned outline, or each of its parts'."""
    first, second = seen_axes
    if turned is not None:
        moved = turned.moved(origin[_INDEX[axes[0]]], origin[_INDEX[axes[1]]])
        return [moved if axes == seen_axes else moved.swapped()]
    found = []
    for part, centre in parts:
        c = (centre[first], centre[second])
        half = part.half if axes == seen_axes else (part.half[1], part.half[0])
        found.append(Shape.disc(c, part.half[0]) if part.disc else Shape.rect(c, half))
    return found


def _inside_bore(mouth: list[tuple[Part, dict[str, float]]], axes: tuple[str, str], tube: Instance,
                 face: FlatFace, item: Item, turned: Shape | None = None, at: Vec | None = None) -> bool:  # fmt: skip
    """Whether a cut's mouth lies within the bore of a tube standing over it (a turned mouth's turned outline)."""
    r = _size(item, "inner_diameter") / 2
    first, second = axes
    o1, o2 = tube.origin[_INDEX[first]], tube.origin[_INDEX[second]]
    if turned is not None and at is not None:
        bore = Shape.disc((o1, o2), r)
        moved = turned.moved(at[_INDEX[first]], at[_INDEX[second]])
        return boundary_within(
            moved.pieces, lambda q: shape_holds(bore, q), bore.pieces
        )
    for part, centre in mouth:
        c1, c2 = centre[first] - o1, centre[second] - o2
        reach = (
            fs.hypot(c1, c2) + part.half[0]
            if part.disc
            else fs.hypot(abs(c1) + part.half[0], abs(c2) + part.half[1])
        )
        if reach > r + EPS:
            return False
    return True


@dataclass
class _Print:
    item: str
    index: int
    parts: tuple[Part, ...]
    at: tuple[float, float]
    half: tuple[float, float]  # half the outline's box
    #: A turned item's outline (its ``parts`` then the box round it, for finding it).
    shape: Shape | None = None


def _pieces_of(p: _Print) -> list[Piece]:
    """A print's outline where it is: its turned outline, or each of its parts'."""
    if p.shape is not None:
        return list(p.shape.moved(*p.at).pieces)
    found: list[Piece] = []
    for part in p.parts:
        c = (part.centre[0] + p.at[0], part.centre[1] + p.at[1])
        found += (
            Shape.disc(c, part.half[0]) if part.disc else Shape.rect(c, part.half)
        ).pieces
    return found


def _print_within(inner: _Print, outer: _Print) -> bool:
    """Whether one print lies wholly in another; exactly, for a turned one too."""
    if inner.shape is None and outer.shape is None:
        return outline_within(inner.parts, inner.at, outer.parts, outer.at)
    pieces = _pieces_of(inner)
    if outer.shape is not None:
        region = outer.shape.moved(*outer.at)
        return boundary_within(pieces, lambda q: shape_holds(region, q), region.pieces)
    return boundary_within(
        pieces,
        lambda q: _point_in_parts(outer.parts, outer.at, q[0], q[1]),
        _pieces_of(outer),
    )


class _Footprints:
    """What stands on one flat face, and what is cut into it, found by where it is.

    Standing items are filed by their centre, cuts by every cell their box
    covers, in a grid of at most 65 x 65 cells over the face: so each new copy
    is compared with the few near it, never with every copy on the face.
    """

    _CELLS = 64

    def __init__(self, face: FlatFace) -> None:
        self.half = face.half
        self.cell = max(face.half[0], face.half[1], EPS) * 2 / self._CELLS
        self.standing: list[_Print] = []
        self.cuts: list[_Print] = []
        self._standing_cells: dict[tuple[int, int], list[int]] = {}
        self._standing_box_cells: dict[tuple[int, int], list[int]] = {}
        self._cut_cells: dict[tuple[int, int], list[int]] = {}

    def _index(self, u: float, k: int) -> int:
        return min(max(math.floor((u + self.half[k]) / self.cell), 0), self._CELLS)

    def _cells(self, p: _Print) -> list[tuple[int, int]]:
        lo = [p.at[k] - p.half[k] - EPS for k in (0, 1)]
        hi = [p.at[k] + p.half[k] + EPS for k in (0, 1)]
        return [(i, j) for i in range(self._index(lo[0], 0), self._index(hi[0], 0) + 1)
                for j in range(self._index(lo[1], 1), self._index(hi[1], 1) + 1)]  # fmt: skip

    def _cell(self, p: _Print) -> tuple[int, int]:
        return self._index(p.at[0], 0), self._index(p.at[1], 1)

    def cuts_round(self, p: _Print) -> list[_Print]:
        """The cuts whose box holds this standing copy's centre."""
        return [self.cuts[n] for n in self._cut_cells.get(self._cell(p), [])]

    def standing_in(self, p: _Print) -> list[_Print]:
        """The standing copies whose centres lie in this cut's box."""
        found = {n for key in self._cells(p) for n in self._standing_cells.get(key, [])}
        return [self.standing[n] for n in sorted(found)]

    def standing_over(self, p: _Print) -> list[_Print]:
        """The standing copies whose boxes hold this cut's centre: those that may cover its mouth."""
        return [self.standing[n] for n in self._standing_box_cells.get(self._cell(p), [])]

    def add(self, p: _Print, cuts: bool) -> None:
        if cuts:
            self.cuts.append(p)
            for key in self._cells(p):
                self._cut_cells.setdefault(key, []).append(len(self.cuts) - 1)
        else:
            self.standing.append(p)
            self._standing_cells.setdefault(self._cell(p), []).append(
                len(self.standing) - 1
            )
            for key in self._cells(p):
                self._standing_box_cells.setdefault(key, []).append(len(self.standing) - 1)


def _boxed(inner: _Print, outer: _Print) -> bool:
    return all(
        abs(inner.at[k] - outer.at[k]) + inner.half[k] <= outer.half[k] + EPS
        for k in (0, 1)
    )


def _print_of(item: Item, index: int, face: FlatFace, at: tuple[float, float], layout: Layout) -> _Print:
    """What a copy of an item covers on a flat face, at ``at`` on it: its outline there, or the box round its turned
    one (and that outline)."""
    turned = turned_outline(item, layout, face.axes)
    if turned is None and SOLVE[item.kind].profiled:
        # An extrusion's or a revolution's foot is its outline, not parts (generated part 2279: a pulley's foot, read
        # as nothing, was taken for wholly within a pocket of its own outline beside it).
        turned = _footing(item)
    if turned is None:
        parts = _outline(item, layout, face.axes)
        return _Print(item.id, index, parts, at, bbox(parts))
    (l1, l2), (h1, h2) = turned.box()
    box = (Part(((l1 + h1) / 2, (l2 + h2) / 2), ((h1 - l1) / 2, (h2 - l2) / 2)),)
    return _Print(item.id, index, box, at, bbox(box), turned)


def _check_over_openings(item: Item, copy: Instance, face: FlatFace, host: tuple[str, int, str], layout: Layout,
                         at: str) -> None:  # fmt: skip
    """Nothing stands wholly over a cut's mouth, and no cut takes away all that something stands on.

    Either way, what stands there would be held up by nothing
    (docs/definitions/frame.md): asked about, with the values that put them
    there. Letters are left out: their box isn't their shape.
    """
    here = _print_of(item, copy.index, face, face.frame.on(copy.origin), layout)
    cuts = SOLVE[item.kind].cut
    found = layout.footprints.setdefault(host, _Footprints(face))
    for other in found.standing_in(here) if cuts else found.cuts_round(here):
        standing, mouth = (other, here) if cuts else (here, other)
        if not _boxed(standing, mouth) or not _print_within(standing, mouth):
            continue
        owner = layout.items[other.item]
        values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                  *_item_values(owner, *_outline_fields(owner)), *_place_values(owner)]  # fmt: skip
        if cuts:
            message = f"{item.id} copy {copy.index + 1} takes away all that {other.item} copy {other.index + 1} stands on"
        else:
            message = f"{item.id} copy {copy.index + 1} stands wholly over the mouth of {other.item} copy {other.index + 1}"
        layout.problem("question", at, message + ": nothing would hold it up", values)
        break
    else:
        _check_mouth_covered(item, copy, here, found, cuts, layout, at)
        if not cuts and SOLVE[item.kind].sinks(item):
            _check_sunk_fills(item, copy, here, found, layout, at)
        if cuts:
            _check_cut_within(item, copy, here, found, layout, at)
    found.add(here, cuts)


def _cut_reach(item: Item, copy: Instance, layout: Layout) -> float | None:
    """How deep a cut goes in from its face, square to it: its depth, or right through the material under it (as deep
    as any); None where that isn't known here (leaning, out of its face, or through the next face not yet found)."""
    if copy.direction is not None or copy.out:
        return None
    end = end_of(item)
    if isinstance(end, ThroughAll) and not isinstance(end, (ThroughEverything, ThroughNext)):
        return math.inf
    return cut_depth(item, copy, layout)


def _check_cut_within(item: Item, copy: Instance, here: _Print, found: _Footprints, layout: Layout, at: str) -> None:
    """A cut whose mouth lies wholly within another's on the same face, the other as deep or deeper, made before it
    or after: it is nowhere on the part, all of it the other's (made after, it removes nothing; made before, the
    other takes it all away). Asked about, with the values that put them there: deeper, or elsewhere (a fuzz's hole
    within a round pocket's mouth, the pocket deeper, refused; a pocket within one as deep, its sizes nowhere to
    measure)."""
    mine = _cut_reach(item, copy, layout)
    if mine is None:
        return
    for other in found.cuts:
        if other.item == item.id:
            continue  # copies of one item: held apart (_check_overlaps)
        owner = layout.items[other.item]
        placed = layout.instances.get(other.item) or []
        if other.index >= len(placed):
            continue
        theirs = _cut_reach(owner, placed[other.index], layout)
        if theirs is None:
            continue
        if theirs >= mine - EPS and _boxed(here, other) and _print_within(here, other):
            inner, outer = (item, here), (owner, other)
        elif mine >= theirs - EPS and _boxed(other, here) and _print_within(other, here):
            inner, outer = (owner, other), (item, here)
        else:
            continue
        values = [*_item_values(item, *_outline_fields(item)), *_place_values(item), item.get("depth"),
                  *_item_values(owner, *_outline_fields(owner)), *_place_values(owner), owner.get("depth")]  # fmt: skip
        layout.problem("question", at,
                       f"{inner[0].id} copy {inner[1].index + 1} lies wholly within the mouth of {outer[0].id} copy "
                       f"{outer[1].index + 1}, on the same face and no deeper: it is nowhere on the part, all of it "
                       f"{outer[0].id}'s. Should it go deeper, or lie elsewhere?", values)  # fmt: skip
        return


#: Points round a round cut's tool and along it, tried for lying within another's (:func:`_check_swallowed`).
_SWALLOWED_ROUND, _SWALLOWED_ALONG = 12, 5


def _check_swallowed(spec: PartSpec, layout: Layout, position: Mapping[str, int]) -> None:
    """A round cut whose whole tool lies within another round cut's, wherever each is on the part, is nowhere on the
    part, all of it the other's, as one within another's mouth on the same face is (:func:`_check_cut_within`): a
    fuzz's hole 1.04 mm across on a round pocket's floor, where a hole 4.16 mm across through everything comes out of
    the rod across the pocket (OpenCascade's cut removed nothing: V2-stage4b-0c.md 3.5, revision 28, step 4's
    seventy-fifth part). Each held along its axis from its point as deep as it goes (right through, as the solver
    found it), and as wide as its bore: the outer one's counterbore or countersink left out (it holds no less), an
    inner one with one not asked about. Asked about, with the values that put them there."""
    rounds: list[tuple[Item, Instance, float, float]] = []
    for item in spec.items:
        across = layout.diameters.get(item.id)
        if not SOLVE[item.kind].cut or across is None or item.id in layout.unplaced:
            continue
        for inst in layout.instances.get(item.id, []):
            if inst.direction is not None or inst.out:
                continue
            depth = inst.depth if inst.depth is not None else _cut_reach(item, inst, layout)
            if depth is not None and math.isfinite(depth) and depth > EPS:
                rounds.append((item, inst, across / 2, depth))
    for item, inst, radius, depth in rounds:
        if item.get("counterbore") is not None or item.get("countersink") is not None:
            continue
        points = _bore_points(inst, radius, depth)
        for other, there, wide, deep in rounds:
            if other.id == item.id or not all(_in_bore(there, wide, deep, p) for p in points):
                continue
            values = [*_item_values(item, *_outline_fields(item)), *_place_values(item), item.get("depth"),
                      *_item_values(other, *_outline_fields(other)), *_place_values(other), other.get("depth")]  # fmt: skip
            layout.problem("question", pointer("items", position[item.id]),
                           f"{item.id} copy {inst.index + 1} lies wholly within {other.id} copy {there.index + 1}, "
                           f"all of its cut {other.id}'s: it is nowhere on the part. Should it lie elsewhere?",
                           values)  # fmt: skip
            break


def _check_letters_held(spec: PartSpec, layout: Layout, position: Mapping[str, int]) -> None:
    """Embossed letters stand on their face: a letter (or a piece of one: an i's dot) wholly over a cut's mouth there
    stands on nothing (a fuzz's QA embossed over a hole 13 mm across, built in three pieces, and held by the judge
    alone: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part). Asked about, as anything standing over a
    mouth is (:func:`_check_over_openings`, which leaves letters out: their box isn't their shape)."""
    from .items.checks._common import coming_out
    from .items.solve.text import letter_pieces

    for item in spec.items:
        entry = SOLVE[item.kind]
        if not entry.lettered or not entry.embossed(item) or item.id in layout.unplaced:
            continue
        for inst in layout.instances.get(item.id, []):
            face = layout.faces.get(inst.host[:2], {}).get(inst.host[2]) if inst.host is not None else None
            found = layout.footprints.get(inst.host) if inst.host is not None else None
            if not isinstance(face, FlatFace) or inst.host is None:
                continue
            mouths = [(cut.item, cut.index, "the mouth of", partial(_in_print, cut))
                      for cut in (found.cuts if found is not None else ())]  # fmt: skip
            ends = [(other.id, cut.index, "where it comes out,", partial(_in_one, shapes))
                    for other, cut, shapes in coming_out(spec, face, inst.host, layout)]  # fmt: skip
            if not mouths and not ends:
                continue
            upright, at = face.upright(), (inst.local or inst).origin
            for letter, points in letter_pieces(item, upright, upright.frame.on(at)):
                over = next((o for o in [*mouths, *ends] if all(o[3](p) for p in points)), None)
                if over is None:
                    continue
                owner = layout.items[over[0]]
                values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                          *_item_values(owner, *_outline_fields(owner)), *_place_values(owner)]  # fmt: skip
                layout.problem("question", pointer("items", position[item.id]),
                               f"{item.id}'s {letter!r} stands wholly over {over[2]} {over[0]} copy "
                               f"{over[1] + 1}: nothing would hold it up", values)  # fmt: skip
                break


def _in_one(shapes: Iterable[Shape], p: tuple[float, float]) -> bool:
    """Whether a point is in any of some outlines."""
    return any(shape_holds(shape, p) for shape in shapes)


def _in_print(cut: _Print, p: tuple[float, float]) -> bool:
    """Whether a point of a face is in a cut's mouth there."""
    if cut.shape is not None:
        return shape_holds(cut.shape.moved(*cut.at), p)
    return _point_in_parts(cut.parts, cut.at, p[0], p[1])


def _check_wall_touching(spec: PartSpec, layout: Layout, position: Mapping[str, int]) -> None:
    """A round cut along a frame axis whose wall just touches a side of a box it goes into or through, along that
    side (a block's, a post's, a rib's, a square-ended tab's, upright and unturned): the part meets itself along a line
    there (a fuzz's hole 2.2 mm across through everything, its wall touching the underside of a post 1.48 mm thick it
    went through, its edge's end held by neither the build nor the judge: V2-stage4b-0c.md 3.5, revision 28, step 4's
    seventy-fifth part), as copies just touching do (:func:`_check_touching_apart`). So a round side whose axis runs
    the same way (:func:`_touches_round`). Asked how far clear of it, or into it."""
    boxes: list[tuple[Item, Instance]] = []
    for other in spec.items:
        entry = SOLVE[other.kind]
        if not entry.prism or entry.cut or other.id in layout.unplaced or _choice_of(other, "end") == "round":
            continue
        place = _place_of(other)
        if (place is not None and place.turn is not None) or other.id in layout.shells:
            continue
        for there in layout.instances.get(other.id, []):
            if there.lo is not None and there.hi is not None and there.frame is None and there.direction is None:
                boxes.append((other, there))
    for item in spec.items:
        across = layout.diameters.get(item.id)
        if not SOLVE[item.kind].cut or across is None or item.id in layout.unplaced:
            continue
        for inst in layout.instances.get(item.id, []):
            up = _direction_of(inst.normal)
            depth = inst.depth if inst.depth is not None else _cut_reach(item, inst, layout)
            if up is None or inst.direction is not None or inst.out or depth is None:
                continue
            k = "xyz".index(up[1])
            way = -1.0 if up[0] == "+" else 1.0  # into the part, along k
            ends = sorted((inst.origin[k], inst.origin[k] + way * min(depth, 1e6)))
            for (owner, index), faces in layout.faces.items():
                for name, face in faces.items():
                    if owner == item.id or not isinstance(face, SideFace) or not _touches_round(inst, across / 2, k, ends, face):
                        continue
                    if inst.host is not None and inst.host[:2] == (owner, index) and not name.startswith("inner"):
                        continue  # its own face's edge: touching it is asked about there
                    other = layout.items[owner]
                    values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                              *_item_values(other, *_outline_fields(other)), *_place_values(other)]  # fmt: skip
                    layout.problem("question", pointer("items", position[item.id]),
                                   f"{item.id} copy {inst.index + 1}'s wall just touches the {name} of {owner} copy "
                                   f"{index + 1}, where the part would meet itself: should it stand clear of it, or cut "
                                   "into it?", values)  # fmt: skip
                    return
            for other, there in boxes:
                if inst.host is not None and inst.host[:2] == (other.id, there.index):
                    continue  # its own face's sides bound its mouth: touching one is touching the face's edge, asked
                lo, hi = there.lo, there.hi
                assert lo is not None and hi is not None
                if ends[1] <= lo[k] + EPS or ends[0] >= hi[k] - EPS:
                    continue  # it doesn't reach along the box
                for j in (n for n in range(3) if n != k):
                    m = 3 - k - j
                    for plane, side in ((lo[j], "-"), (hi[j], "+")):
                        if abs(abs(inst.origin[j] - plane) - across / 2) > EPS:
                            continue
                        if not lo[m] + EPS < inst.origin[m] < hi[m] - EPS:
                            continue  # the line it touches along is off that side
                        values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                                  *_item_values(other, *_outline_fields(other)), *_place_values(other)]  # fmt: skip
                        layout.problem("question", pointer("items", position[item.id]),
                                       f"{item.id} copy {inst.index + 1}'s wall just touches the {side}{'xyz'[j]} side "
                                       f"of {other.id} copy {there.index + 1} along a line, where the part would meet "
                                       "itself: should it stand clear of it, or cut into it?", values)  # fmt: skip
                        return


def _touches_round(inst: Instance, radius: float, k: int, ends: Sequence[float], face: SideFace) -> bool:
    """Whether a round cut's wall (from ``ends[0]`` to ``ends[1]`` along the axis ``k``) just touches a round side about
    an axis the same way, along a line where the part would meet itself: a rod's from within it; a bore's (a hollow's)
    from outside it, or from within where the cut goes on past the bore's end, through its floor, whose rim there
    narrows to nothing (a fuzz's hole through the bottom of a hollow rod, its edge just at the hollow's wall: V2-
    stage4b-0c.md 3.5, revision 28, step 4's eighty-first part)."""
    if face.local is not None or face.half is not None or "xyz".index(face.axis) != k:
        return False
    low, high = face.start[k], face.start[k] + face.length
    if ends[1] <= low + EPS or ends[0] >= high - EPS:
        return False
    d = fs.hypot(*(inst.origin[j] - face.start[j] for j in range(3) if j != k))
    if d <= EPS:
        return False  # about one axis: one wall as wide as the other goes on from it
    if face.outward:
        return abs(d + radius - face.radius) <= EPS
    past = ends[0] < low - EPS or ends[1] > high + EPS
    return abs(d - radius - face.radius) <= EPS or (past and abs(d + radius - face.radius) <= EPS)


def _check_pinched(spec: PartSpec, layout: Layout, position: Mapping[str, int]) -> None:
    """What stands on a flat face and what is cut into it, their outlines there touching so that the part would meet
    itself (V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part): a cut's mouth and a foot over some of it
    whose edges run along each other or touch from the same side (a fuzz's tab as wide as the slot whose end it stood
    over: its sides rose from the edges the slot's walls went down from; a post's side touching a countersink's rim
    under it), two feet or two mouths touching at a point from outside each other (two different bosses side by side,
    as copies of one are asked about: :func:`_check_touching_apart`). Not where another stands over the place, or is
    cut there. A foot's corner touching the wall round the face it stands on (a pocket's floor's), so too, as a round
    one's side is (:func:`_against_a_wall`: a fuzz's hexagon as wide as the pocket it stood in). Asked: clear of each
    other, or further over."""
    for host, found in layout.footprints.items():
        wall = _wall_shape(layout.faces.get((host[0], host[1]), {}).get(host[2]))
        if wall is not None:
            for p in found.standing:
                feet = [_anticlockwise(s) for s in _print_shapes(p)]
                item = layout.items[p.item]
                if SOLVE[item.kind].lettered or item.get("start") is not None or leaning(item) or (
                        all(len(s.pieces) <= 2 for s in feet) or _pinch(feet, [wall], True, False, along=False) is None):  # fmt: skip
                    continue
                layout.problem("question", pointer("items", position[p.item]),
                               f"{p.item} copy {p.index + 1} touches the wall at the edge of face {host[2]} of {host[0]} "
                               "along a line, where the part would meet itself: how far clear of the wall should it "
                               "stand?", [*_item_values(item, *_outline_fields(item)), *_place_values(item)])  # fmt: skip
                return
        prints = [(p, False) for p in found.standing] + [(p, True) for p in found.cuts]
        prints = [(p, cut) for p, cut in prints
                  if not SOLVE[layout.items[p.item].kind].lettered and layout.items[p.item].get("start") is None
                  and not leaning(layout.items[p.item])]  # fmt: skip
        prints.sort(key=lambda x: x[0].at[0] - x[0].half[0])
        shapes: dict[int, list[Shape]] = {}
        open_: list[int] = []
        for n, (here, cut) in enumerate(prints):
            low = here.at[0] - here.half[0]
            open_ = [m for m in open_ if prints[m][0].at[0] + prints[m][0].half[0] >= low - 2 * EPS]
            for m in open_:
                other, theirs = prints[m]
                if abs(other.at[1] - here.at[1]) > other.half[1] + here.half[1] + 2 * EPS:
                    continue
                mine = shapes.setdefault(n, [_anticlockwise(s) for s in _print_shapes(here)])
                yours = shapes.setdefault(m, [_anticlockwise(s) for s in _print_shapes(other)])
                at = _pinch(mine, yours, cut != theirs, here.item == other.item, along=cut != theirs)
                if at is None or any(k not in (n, m) and _strictly_in(at[:2], prints[k][0]) for k in range(len(prints))):
                    continue
                one, two = (here, other) if position[here.item] > position[other.item] else (other, here)
                a, b = layout.items[one.item], layout.items[two.item]
                values = [*_item_values(a, *_outline_fields(a)), *_place_values(a),
                          *_item_values(b, *_outline_fields(b)), *_place_values(b)]  # fmt: skip
                name = f"{one.item} copy {one.index + 1} and {two.item} copy {two.index + 1}"
                how = ("the foot of the one stands over some of the mouth of the other, and their edges "
                       + ("run together" if at[2] else "touch") if cut != theirs else "they just touch")  # fmt: skip
                layout.problem("question", pointer("items", position[one.item]),
                               f"{name}: on the face they share, {how}, where the part would meet itself: should "
                               "they be clear of each other, or overlap by more?", values)  # fmt: skip
                return
            open_.append(n)
        if found.cuts and _pinched_coming_out(spec, layout, host, [p for p, cut in prints if cut], position):
            return


def _pinched_coming_out(spec: PartSpec, layout: Layout, host: tuple[str, int, str], cuts: Sequence[_Print],
                        position: Mapping[str, int]) -> bool:  # fmt: skip
    """Whether what is cut into a flat face touches what is cut into another and comes out on it, as two mouths there
    do (:func:`_check_pinched`), and it is asked about: two slots, one from each end of a rod."""
    from .items.checks._common import coming_out

    face = layout.faces.get((host[0], host[1]), {}).get(host[2])
    if not isinstance(face, FlatFace) or face.local is not None or not cuts:
        return False
    for other, inst, shapes in coming_out(spec, face, host, layout):
        yours = [_anticlockwise(s) for s in shapes]
        for here in cuts:
            mine = [_anticlockwise(s) for s in _print_shapes(here)]
            at = _pinch(mine, yours, False, here.item == other.id, along=False)
            if at is None or any(p is not here and _strictly_in(at[:2], p) for p in cuts):
                continue
            item = layout.items[here.item]
            layout.problem("question", pointer("items", position[here.item]),
                           f"{here.item} copy {here.index + 1} and {other.id} copy {inst.index + 1}, which comes out on the "
                           f"face it is cut into ({host[2]} of {host[0]}), just touch there, where the part would meet "
                           "itself: should they be clear of each other, or overlap by more?",
                           [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                            *_item_values(other, *_outline_fields(other)), *_place_values(other)])  # fmt: skip
            return True
    return False


def _anticlockwise(shape: Shape) -> Shape:
    return shape if shape.signed_area() > 0 else shape.reversed()


def _strictly_in(at: tuple[float, float], p: _Print) -> bool:
    if any(abs(at[k] - p.at[k]) > p.half[k] for k in (0, 1)):
        return False
    return any(shape.inside(at) and shape.distance(at) > 1e-5 for shape in _print_shapes(p))


def _wall_shape(face: Face | None) -> Shape | None:
    """The outline of a flat face at whose edge a wall rises (:func:`_walls`); None for any other."""
    if not isinstance(face, FlatFace) or _walls(face) <= 0.0:
        return None
    if face.shape == "rect":
        return _anticlockwise(Shape.rect((0.0, 0.0), face.half, face.corners))
    if face.shape == "profile" and face.profile is not None:
        return _anticlockwise(face.profile)
    return Shape.disc((0.0, 0.0), face.half[0]) if face.shape == "disc" else None


def _pinch(mine: Sequence[Shape], yours: Sequence[Shape], same_side: bool, copies: bool, *,
           along: bool) -> tuple[float, float, bool] | None:  # fmt: skip
    """Where two prints' outlines touch so that the part would meet itself (:func:`_check_pinched`): their insides on the
    ``same_side`` there (a foot's and a mouth's) or on either side; ``along``, running along each other too, not only at
    a point, or else only where they part again at no angle (:func:`_cusp`); ``copies``, two of one item's (two round
    ones are asked about already). The place, and whether they run along each other there."""

    def inner(at: tuple[float, float], shapes: Sequence[Shape], own: Shape) -> bool:
        return any(s is not own and (s.inside(at) or s.distance(at) <= 1e-6) for s in shapes)

    for a in mine:
        for b in yours:
            if copies and len(a.pieces) <= 2 and len(b.pieces) <= 2:
                continue
            for p in a.pieces:
                for q in b.pieces:
                    met = grazes(p, q)
                    if met is None:
                        continue
                    at, same, run = met
                    if same is not same_side or inner(at, mine, a) or inner(at, yours, b):
                        continue
                    if along or not run:
                        return at[0], at[1], run
                    end = _cusp(p, q, mine, yours)
                    if end is not None:
                        return end[0], end[1], True
            for one, other, whose, theirs in ((a, b, mine, yours), (b, a, yours, mine)):
                for n, before in enumerate(one.pieces):
                    after = one.pieces[(n + 1) % len(one.pieces)]
                    for q in other.pieces:
                        within = corner_against(before, after, q)
                        at = before.ends()[1]
                        if within is not None and within is same_side and not inner(at, whose, one) and (
                                not inner(at, theirs, other)):  # fmt: skip
                            return at[0], at[1], False
    return None


def _cusp(p: Piece, q: Piece, mine: Sequence[Shape], yours: Sequence[Shape]) -> tuple[float, float] | None:
    """Where two outlines that run along each other, side by side, part again at no angle: one of them turns off round
    an end tangent to the line they share, and what is left between them starts from nothing there (a fuzz's slot,
    round-ended, its short side on the wall of another beside it: V2-stage4b-0c.md 3.5, revision 28, step 4's
    eighty-first part). None where neither does (at a corner), or they aren't straight."""
    if not isinstance(p, Line) or not isinstance(q, Line):
        return None
    way = (p.b[0] - p.a[0], p.b[1] - p.a[1])
    long = fs.hypot(*way)
    way = (way[0] / long, way[1] / long)
    ts = sorted((c[0] - p.a[0]) * way[0] + (c[1] - p.a[1]) * way[1] for c in (q.a, q.b))
    for t, on in ((max(ts[0], 0.0), -1.0), (min(ts[1], long), 1.0)):
        past = (p.a[0] + (t + on * _PARTED) * way[0], p.a[1] + (t + on * _PARTED) * way[1])
        off = [min(s.distance(past) for s in shapes) for shapes in (mine, yours)]
        if max(off) < 0.1 * _PARTED and max(off) > 0.0 and not any(
                s.inside(past) and s.distance(past) > 1e-9 for s in (*mine, *yours)):  # fmt: skip
            return p.a[0] + t * way[0], p.a[1] + t * way[1]
    return None


#: How far past where two outlines stop running along each other they are looked at (mm): :func:`_cusp`.
_PARTED = 1e-3


def _bore_points(inst: Instance, radius: float, depth: float) -> list[Vec]:
    """Points of a round cut's tool, from its point along its way in as deep as ``depth``: on its axis and round it
    just within its wall, at its mouth's end, its far end's and between, each just within them."""
    way = (-inst.normal[0], -inst.normal[1], -inst.normal[2])
    k = min(range(3), key=lambda i: abs(way[i]))
    e1 = [(1.0 if i == k else 0.0) - way[k] * way[i] for i in range(3)]
    size = fs.hypot(*e1)
    e1 = [x / size for x in e1]
    e2 = [way[(i + 1) % 3] * e1[(i + 2) % 3] - way[(i + 2) % 3] * e1[(i + 1) % 3] for i in range(3)]
    found: list[Vec] = []
    near = min(10 * EPS, depth / 4)
    for b in range(_SWALLOWED_ALONG):
        t = near + (depth - 2 * near) * b / (_SWALLOWED_ALONG - 1)
        for rho, count in ((0.0, 1), (max(radius - 10 * EPS, 0.0), _SWALLOWED_ROUND)):
            for a in range(count):
                sin, cos = fs.sincos(2 * math.pi * a / count)
                found.append((inst.origin[0] + t * way[0] + rho * (cos * e1[0] + sin * e2[0]),
                              inst.origin[1] + t * way[1] + rho * (cos * e1[1] + sin * e2[1]),
                              inst.origin[2] + t * way[2] + rho * (cos * e1[2] + sin * e2[2])))  # fmt: skip
    return found


def _in_bore(inst: Instance, radius: float, depth: float, p: Vec) -> bool:
    """Whether a point lies strictly within a round cut's tool, from its point along its way in as deep as ``depth``."""
    d = (p[0] - inst.origin[0], p[1] - inst.origin[1], p[2] - inst.origin[2])
    t = -(d[0] * inst.normal[0] + d[1] * inst.normal[1] + d[2] * inst.normal[2])
    if not EPS < t < depth - EPS:
        return False
    w = (d[0] + t * inst.normal[0], d[1] + t * inst.normal[1], d[2] + t * inst.normal[2])
    return fs.hypot(*w) < radius - EPS


def _check_side_within(spec: PartSpec, layout: Layout, position: Mapping[str, int]) -> None:
    """Round a side, as on a flat face (:func:`_check_cut_within`): a cut all within another's there, the other as
    deep or deeper, is nowhere on the part, all of it the other's (a fuzz's round-ended slot round a rod's side within
    a square-ended one 4.5 degrees round from it, as wide and twice as deep: OpenCascade's cut removed nothing:
    V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-eighth part). Each held as it is cut, square to the side at its
    point from the plane touching it there: points of the one within the side, every one within the other. Asked
    about, with the values that put them there."""
    cuts: dict[tuple[str, int, str], list[tuple[Item, Instance]]] = {}
    for item in spec.items:
        if not SOLVE[item.kind].cut or SOLVE[item.kind].lettered or item.id in layout.unplaced:
            continue
        for inst in layout.instances.get(item.id, []):
            face = layout.faces.get(inst.host[:2], {}).get(inst.host[2]) if inst.host is not None else None
            if (isinstance(face, SideFace) and face.outward and face.local is None and face.half is None
                    and inst.local is None and inst.direction is None and inst.frame is None):  # fmt: skip
                cuts.setdefault(inst.host, []).append((item, inst))  # type: ignore[arg-type]
    for host, there in cuts.items():
        face = layout.faces[host[:2]][host[2]]
        assert isinstance(face, SideFace)
        for i, (a_item, a) in enumerate(there):
            for b_item, b in there[i + 1:]:
                if a_item.id == b_item.id:
                    continue  # copies of one item: held apart (_check_overlaps)
                for inner, outer in (((a_item, a), (b_item, b)), ((b_item, b), (a_item, a))):
                    if not _side_cut_within(inner, outer, face, layout):
                        continue
                    values = [*_item_values(inner[0], *_outline_fields(inner[0])), *_place_values(inner[0]),
                              inner[0].get("depth"), *_item_values(outer[0], *_outline_fields(outer[0])),
                              *_place_values(outer[0]), outer[0].get("depth")]  # fmt: skip
                    layout.problem("question", pointer("items", position[inner[0].id]),
                                   f"{inner[0].id} copy {inner[1].index + 1} lies wholly within {outer[0].id} copy "
                                   f"{outer[1].index + 1}, round the same side and no deeper: it is nowhere on the "
                                   f"part, all of it {outer[0].id}'s. Should it go deeper, or lie elsewhere?",
                                   values)  # fmt: skip
                    return


def _side_cut_within(inner: tuple[Item, Instance], outer: tuple[Item, Instance], face: SideFace,
                     layout: Layout) -> bool:  # fmt: skip
    """Whether all of a cut round a side within it lies within another cut there (:func:`_check_side_within`)."""
    axis = _axis_vec(face.axis)

    def frame(inst: Instance) -> tuple[Vec, Vec, Vec]:
        n = inst.normal
        t = (axis[1] * n[2] - axis[2] * n[1], axis[2] * n[0] - axis[0] * n[2], axis[0] * n[1] - axis[1] * n[0])
        size = fs.hypot(*t)
        return n, (t[0] / size, t[1] / size, t[2] / size), axis

    def reach(item: Item, inst: Instance) -> float | None:
        found = _cut_reach(item, inst, layout)
        return None if found is None else min(found, face.wall)

    deep_in, deep_out = reach(*inner), reach(*outer)
    if deep_in is None or deep_out is None:
        return False
    axes = _round_outline_axes(inner[0], face)
    mine, theirs = _outline(inner[0], layout, axes), _outline(outer[0], layout, _round_outline_axes(outer[0], face))
    if not mine or not theirs:
        return False
    (n1, t1, a1), (n2, t2, a2) = frame(inner[1]), frame(outer[1])
    o1, o2 = inner[1].origin, outer[1].origin
    steps = [k / 4 for k in range(5)]
    kept = 0
    for part in mine:
        (c0, c1), (h0, h1) = part.centre, part.half
        for f0 in steps:
            for f1 in steps:
                u, v = c0 + (2 * f0 - 1) * h0 * (1 - 1e-6), c1 + (2 * f1 - 1) * h1 * (1 - 1e-6)
                if part.disc and fs.hypot(u - c0, v - c1) > h0 * (1 - 1e-6):
                    continue
                # Its line square to the side there runs within the rod from where it meets the side to its
                # depth: within the other there both ends are (each bound on the other is straight along it).
                if abs(u) >= face.radius:
                    continue
                enter = face.radius - math.sqrt(face.radius * face.radius - u * u) + 1e-6
                if enter >= deep_in:
                    continue
                for depth in (enter, deep_in):
                    p = tuple(o1[k] + u * t1[k] + v * a1[k] - depth * n1[k] for k in range(3))
                    off = tuple(p[k] - face.start[k] for k in range(3))
                    along = sum(off[k] * axis[k] for k in range(3))
                    if not EPS < along < face.length - EPS:
                        continue
                    kept += 1
                    d = tuple(p[k] - o2[k] for k in range(3))
                    s2 = -sum(d[k] * n2[k] for k in range(3))
                    u2, v2 = sum(d[k] * t2[k] for k in range(3)), sum(d[k] * a2[k] for k in range(3))
                    if not -EPS <= s2 <= deep_out + EPS:
                        return False
                    if not any(fs.hypot(u2 - q.centre[0], v2 - q.centre[1]) <= q.half[0] + EPS if q.disc else
                               abs(u2 - q.centre[0]) <= q.half[0] + EPS and abs(v2 - q.centre[1]) <= q.half[1] + EPS
                               for q in theirs):  # fmt: skip
                        return False
    return kept >= 8


def _print_shapes(p: _Print) -> list[Shape]:
    """A print's outline where it is, as shapes: its turned outline, or each of its parts."""
    if p.shape is not None:
        return [p.shape.moved(*p.at)]
    return [(Shape.disc((q.centre[0] + p.at[0], q.centre[1] + p.at[1]), q.half[0]) if q.disc else
             Shape.rect((q.centre[0] + p.at[0], q.centre[1] + p.at[1]), q.half)) for q in p.parts]  # fmt: skip


def _check_sunk_fills(item: Item, copy: Instance, here: _Print, found: _Footprints, layout: Layout, at: str) -> None:
    """What sinks into the face it stands on (a whole ball, half sunk into it), over a cut made there before it: it
    fills the cut where its foot is (its widest section is at the face, its foot), which isn't the cut drafted (a
    fuzz's ball sunk over a slot, the slot's walls filled where the judge measured its width). Asked about, with the
    values that put them there: the cut made after it (cutting it too), or the two apart."""
    mine = _print_shapes(here)
    for cut in found.cuts:
        if not any(shapes_overlap(a, b) for a in mine for b in _print_shapes(cut)):
            continue
        other = layout.items[cut.item]
        values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                  *_item_values(other, *_outline_fields(other)), *_place_values(other)]  # fmt: skip
        layout.problem("question", at, f"{item.id} copy {here.index + 1}, sunk into the face it stands on, fills "
                       f"some of {other.id} copy {cut.index + 1}, cut there before it: should {other.id} be made "
                       f"after it (cutting it too), or {item.id} stand clear of it?", values)  # fmt: skip
        return


def _out_of_face(item: Item, made: list[Instance], layout: Layout, at: str) -> list[Instance]:
    """A cut's second direction (schema 1.15; V2-stage4b-0c.md 3.5, revision 23): each copy as far out of its face as
    it goes, from its mouth back along its way in: a size; through everything made before it in front of its face, and
    on past it (:data:`THROUGH_PAST`); symmetric, a blind cut's depth half each way (:func:`~forge_spec.ends.end_of`
    halves how deep it goes in). Square to a flat face only, not leaning, with no counterbore or countersink, not
    through the next face. Over its mouth, what stands on its face and its mouth lies wholly within it cuts, and what
    stands on that in turn: where it ends within one, it is closed there; where nothing stands over its mouth, it
    changes nothing. Each is asked about. Where it can't be, nothing of it is placed (said)."""
    second = item.get("second")
    start = item.get("start")
    off = mm(start.offset) if isinstance(start, Start) else 0.0  # its mouth off its face (schema 1.16)
    here = at + pointer("second" if second is not None else "start")
    end = end_of(item)
    if leaning(item) or isinstance(end, ThroughNext) or item.get("counterbore") is not None \
            or item.get("countersink") is not None:  # fmt: skip
        layout.issue("unable", here, f"Forge cuts {item.id} on out of its face, or from off it, square to it, with no "
                     "counterbore or countersink, and not through the next face, for now")  # fmt: skip
        return []
    if isinstance(second, Symmetric) and not isinstance(end, Blind):
        layout.issue("fault", here, f"{item.id}'s depth half each way is a blind cut's: give its depth, or how far it "
                     "goes on out of its face")  # fmt: skip
        return []
    found: list[Instance] = []
    for copy in made:
        face = layout.faces.get(copy.host[:2], {}).get(copy.host[2]) if copy.host is not None else None
        if not isinstance(face, FlatFace) or copy.direction is not None:
            layout.issue("fault", here, f"{item.id}'s second direction is square to the flat face it is cut into")
            return []
        n = copy.normal
        if isinstance(second, Through):
            out = _everything_from(copy.origin, (-n[0], -n[1], -n[2]), layout)
        elif isinstance(second, Symmetric):
            assert isinstance(end, Blind)
            out = mm(end.depth) + 2 * off  # half its depth out of its mouth, which is off its face
        else:
            out = off + (mm(second) if isinstance(second, Value) else 0.0)
        if not isinstance(second, Through) and not _comes_out_of(item, copy, face, out, layout, here,
                                                                 nothing=second is not None):  # fmt: skip
            return []
        # Moved with what it is on, as it stands with that upright too: what its tool is made as.
        local = replace(copy.local, out=out) if copy.local is not None else None
        found.append(replace(copy, out=out, local=local))
    return found


def _cut_starts(item: Item, layout: Layout, at: str) -> bool:
    """Whether a cut's mouth off its face (schema 1.16; V2-stage4b-0c.md 3.5, revision 24) opens: into the face, inside
    the material, it is closed at its mouth; out of it, its depth goes in from there, and as deep as that or less it
    doesn't reach the face. Each is asked about (False), before it is placed; leaning, with a counterbore or a
    countersink, or through the next face, it is UNABLE for now, as a second direction is."""
    start = item.get("start")
    assert isinstance(start, Start)
    here = at + pointer("start")
    off = mm(start.offset)
    end = end_of(item)
    if leaning(item) or isinstance(end, ThroughNext) or item.get("counterbore") is not None \
            or item.get("countersink") is not None:  # fmt: skip
        layout.issue("unable", here, f"Forge cuts {item.id} on out of its face, or from off it, square to it, with no "
                     "counterbore or countersink, and not through the next face, for now")  # fmt: skip
        return False
    if off < 0.0:
        layout.problem("question", here, f"{item.id}'s mouth is {-off:g} mm into its face, inside the material, which "
                       "closes it: should it start at its face, or out of it?", [start.offset])  # fmt: skip
        return False
    if isinstance(end, Blind) and mm(end.depth) <= EPS:
        layout.problem("question", here, f"{item.id} starts {off:g} mm out of its face and goes in no further than "
                       "that: it doesn't reach its face. Should it be deeper, or start nearer it?",
                       [start.offset, *_flatten(item.get("depth"))])  # fmt: skip
        return False
    return True


def _comes_out_of(item: Item, copy: Instance, face: FlatFace, out: float, layout: Layout, here: str, *,
                  nothing: bool = True) -> bool:  # fmt: skip
    """Whether a cut going ``out`` out of its face comes out of what stands over its mouth (:func:`_out_of_face`):
    over it, the first standing item its mouth lies wholly within, if its far face is no further out than ``out``,
    then what stands on that far face so, in turn. Ending within one, or with nothing over its mouth at all, it is
    asked about (False)."""
    host = copy.host
    point, n = copy.origin, copy.normal
    left, met, depth = out, False, 0
    values = [*_flatten(item.get("second")), *_flatten(item.get("start")), *_item_values(item, *_outline_fields(item)),
              *_place_values(item)]  # fmt: skip
    while host is not None and depth < 8:
        depth += 1
        on_face = layout.faces.get(host[:2], {}).get(host[2])
        prints = layout.footprints.get(host)
        if not isinstance(on_face, FlatFace) or prints is None:
            break
        mouth = _print_of(item, copy.index, _in_its_axes(item, on_face), on_face.frame.on(point), layout)
        over = None
        for standing in prints.standing_over(mouth):
            if not SOLVE[layout.items[standing.item].kind].solid:
                continue
            met = met or _boxed(standing, mouth) or _print_within(mouth, standing)
            if _print_within(mouth, standing):
                over = standing
                break
        if over is None:
            break
        others = layout.instances.get(over.item, [])
        other = next((c for c in others if c.index == over.index), None)
        if other is None or other.lo is None or other.hi is None:
            break
        level = sum(point[k] * n[k] for k in range(3))
        top = max(sum(c[k] * n[k] for k in range(3)) for c in itertools.product(*zip(other.lo, other.hi, strict=True)))
        height = top - level
        if left < height - EPS:
            layout.problem("question", here,
                           f"{item.id} copy {copy.index + 1} goes on {out:g} mm out of its face and ends within "
                           f"{over.item} copy {over.index + 1}, closing it there: should it go on out of it "
                           f"({height + out - left:g} mm), or stop short of it?",
                           [*values, *_item_values(layout.items[over.item], "height", "length")])  # fmt: skip
            return False
        far = next((name for name, f in layout.faces.get((over.item, over.index), {}).items()
                    if isinstance(f, FlatFace) and all(abs(f.frame.n[k] - n[k]) < EPS for k in range(3))), None)  # fmt: skip
        left -= height
        point = tuple(point[k] + height * n[k] for k in range(3))  # type: ignore[assignment]
        host = (over.item, over.index, far) if far is not None else None
    if nothing and not met and depth <= 1:
        layout.problem("question", here, f"{item.id} copy {copy.index + 1} goes on {out:g} mm out of its face, where "
                       "nothing stands over its mouth: it changes nothing: should it stop at its face?", values)  # fmt: skip
        return False
    return True


def _check_mouth_covered(item: Item, copy: Instance, here: _Print, found: _Footprints, cuts: bool, layout: Layout,
                         at: str) -> None:  # fmt: skip
    """A cut whose mouth what stands on its face, made before it, covers all across, is closed there: cut into the face
    under it, it is a hollow sealed in the part, or a cut from the far side only, which a cut into the face of what
    covers it, or one going on out through it, is meant as (V2-stage4b-0c.md 3.5, revisions 23 and 25). Asked about,
    as a body at its own place over a cut's mouth is (:func:`_check_filled`). What stands on the face over a cut made
    before it, covering its mouth, the part is drafted to be made so: a hollow sealed under a lid (the reference
    parts' covered pocket), which every program makes; it isn't asked about."""
    if not cuts or item.get("second") is not None or item.get("start") is not None:
        return  # going on out of its face, or starting off it, what is over its mouth is looked at (_out_of_face)
    for standing in found.standing_over(here):
        if not _print_within(here, standing):
            continue
        over = layout.items[standing.item]
        if not SOLVE[over.kind].solid:  # a region: its envelope, not yet a solid (stage 5)
            continue
        values = [*_item_values(item, *_outline_fields(item)), *_place_values(item),
                  *_item_values(over, *_outline_fields(over)), *_place_values(over)]  # fmt: skip
        layout.problem("question", at, f"{item.id} copy {here.index + 1}'s mouth is all under {over.id} copy "
                       f"{standing.index + 1}, made before it, which closes it: should {item.id} be cut into "
                       f"{over.id}'s own face, or go on out through it?", values)  # fmt: skip
        return


def _place_on_hosts(item: Item, placed_item: Item, on: On, hosts: list[tuple[int, Face]], layout: Layout,
                    at: str) -> list[Instance]:  # fmt: skip
    """Every copy of an item, on every copy of its host, numbered in order: placed on each as the item names the face's
    axes, and standing as placed (:func:`as_placed`)."""
    end = end_of(item)
    # Right through a flat face of what stands on a ball's surface or a cone's side (revision 28, steps 1 and 2): its
    # far face, along its axis, on through the ball or the cone as a hole there goes (step 4's twenty-first part).
    on_curved = (SOLVE[item.kind].cut and isinstance(end, ThroughAll) and not isinstance(end, ThroughNext)
                 and not isinstance(end, ThroughEverything) and any(isinstance(face, FlatFace) for _, face in hosts)
                 and _stands_on_a_ball(on.item, layout)
                 # Hollowed, its far face's material is its wall: right through comes out into its hollow, as on a flat
                 # face (revision 28, step 4's thirty-sixth part).
                 and on.item not in layout.shells)  # fmt: skip
    if (SOLVE[item.kind].cut and isinstance(end, ThroughAll) and not isinstance(end, ThroughNext)
            and not isinstance(end, ThroughEverything)
            and any((on.item, k, on.face) in layout.floors for k, _ in hosts)):  # fmt: skip
        layout.issue("unable", at + pointer("depth"),
                     f"{item.id} goes right through the floor of {on.item}, hollowed round a side, on a ball or on a "
                     "cone: its foot, carried below it, is solid; Forge cuts into it to a depth, through the next face "
                     "or through everything, for now")  # fmt: skip
        return []
    if on_curved and leaning(item):
        layout.issue("unable", at + pointer("tilt"),
                     f"{item.id} leans, and goes right through what stands on a ball's surface or a cone's side: Forge "
                     "cuts one right through there square to its far face, for now")  # fmt: skip
        return []
    copies: list[_Copy] = []
    motions: list[Rigid | None] = []
    rounded: list[bool] = []  # each copy's host face curved (round a side, on a ball or a cone)
    slanted: list[bool] = []  # each copy's host face a leaning item's far face, the material under it its own
    astride: list[bool] = []  # each copy over a tube's bore and past it, on a pocket's floor round its side
    tabbed: list[bool] = []  # each copy some of it down a tab to its foot, on a pocket's floor in its round end
    for host_index, face in hosts:
        host = (on.item, host_index, on.face)
        motion = face.local
        if motion is not None:
            # A face of a turned item's (1b's third move, step 2), or the round side of what stands on one (step 5.2):
            # placed on as that face upright, then moved.
            # Through the next face, through everything and up to a face too (item 2b's third step): placed upright,
            # how deep along its axis where it is moved to. Round the side of what stands on one, as round any side.
            # A leaning item's faces so too: what stands round its round side, what leans on its flat sides (revision
            # 26, item 5).
            face = _upright(face)
        kind = _HOSTS[type(face)]
        named = _in_its_axes(item, face) if isinstance(face, FlatFace) else face
        layout.motion = motion
        try:
            found = kind.copies(item, named, host, len(hosts), layout, at, len(copies))
        finally:
            layout.motion = None
        if len(copies) + len(found) > MAX_COPIES:
            layout.issue("unable", at, f"more than {MAX_COPIES:,} copies of {item.id} on every "
                         f"copy of {on.item}: Forge places at most {MAX_COPIES:,} of one item")  # fmt: skip
            return []
        for copy in found:
            index = len(copies)
            placed = Instance(item.id, index, copy.instance.origin, copy.instance.normal, copy.instance.host,
                              copy.instance.face_axes, direction=copy.instance.direction, depth=copy.instance.depth)  # fmt: skip
            kind.numbered(item, placed, face, host, copy, layout, at)
            moving = _then(motion, copy.motion)
            if moving is not None:
                _moved_faces((item.id, index), moving, layout, item)
            copies.append(
                _Copy(
                    placed,
                    copy.material,
                    copy.depth_sources,
                    copy.room,
                    copy.room_sources,
                )
            )
            motions.append(moving)
            rounded.append(not isinstance(face, FlatFace))
            # Down to a leaning item's far face: on it, or on what stands on it or is cut into it (revision 26, item 5).
            slanted.append(isinstance(face, FlatFace) and SOLVE[item.kind].cut and reaches_slant(
                face, _outline(item, layout, face.axes), *face.frame.on(copy.instance.origin)) is not None)  # fmt: skip
            # On a pocket's floor round a tube's side, over its bore and past it (revision 28, step 4's 28th part).
            astride.append(isinstance(face, FlatFace) and SOLVE[item.kind].cut and across_astride(
                face, _outline(item, layout, face.axes), *face.frame.on(copy.instance.origin)))  # fmt: skip
            # On a pocket's floor in a round-ended tab's end, down the tab (revision 28, step 4's 49th part).
            tabbed.append(isinstance(face, FlatFace) and SOLVE[item.kind].cut and across_down_the_tab(
                face, _outline(item, layout, face.axes), *face.frame.on(copy.instance.origin)))  # fmt: skip
    if not SOLVE[item.kind].stands:
        found_cuts = [_moved_instance(c.instance, m) for c, m in zip(copies, motions, strict=True)]
        if isinstance(end_of(item), ThroughAll) and not isinstance(end_of(item), (ThroughNext, ThroughEverything)) \
                and any(tabbed):  # fmt: skip
            # Right through a pocket's floor in a round-ended tab's end where some of it would leave the tab by its foot
            # (revision 28, step 4's forty-ninth part): it would go on into what the tab stands on.
            layout.issue("unable", at + pointer("depth"),
                         f"{item.id} goes right through {on.item}'s {on.face}, in a round-ended tab's end, where some of it "
                         "would go on down the tab through its foot: Forge cuts right through there where all of it "
                         "comes out of the tab's sides, for now; give it a depth, or go through the next face or "
                         "through everything")  # fmt: skip
            return []
        if isinstance(end_of(item), ThroughAll) and not isinstance(end_of(item), ThroughNext) and any(astride):
            # Right through a pocket's floor round a tube's side where some of it is over the bore and some past it
            # (revision 28, step 4's twenty-eighth part): over the bore it comes out into it, past it it goes on
            # through the wall, and out of the part all across at once nowhere.
            layout.issue("unable", at + pointer("depth"),
                         f"{item.id} goes right through {on.item}'s {on.face} where some of it is over the bore under "
                         "it and some past it: "
                         "Forge cuts right through there where all of it is over the bore or all past it, for now; "
                         "give it a depth, or go through the next face or through everything")  # fmt: skip
            return []
        if isinstance(end_of(item), ThroughAll) and not isinstance(end_of(item), ThroughNext) and any(slanted):
            # Right through a leaning item's far face (V2-stage4b-0c.md 3.5, revision 26, item 5), or what stands on
            # it or is cut into it: through its own material along its axis and on through what it leans on, as
            # through a standing item and its host.
            if leaning(item):
                layout.issue("unable", at + pointer("tilt"),
                             f"{item.id} leans, and goes right through what comes down to a leaning item's far face: "
                             "Forge cuts one right through there square to it, for now")  # fmt: skip
                return []
            for k, cut in enumerate(found_cuts):
                if slanted[k]:
                    deep = _through_leaning_far(item, cut, on, layout, at)
                    if deep is None:
                        return []
                    found_cuts[k] = _deep(cut, deep)
        if on_curved:
            for k, cut in enumerate(found_cuts):
                deep = _through_curved_far(item, cut, layout, at)
                if deep is None:
                    return []
                found_cuts[k] = _deep(cut, deep)
        if isinstance(end_of(item), ThroughEverything):
            # Through everything from a curved face, or a turned or leaning item's (item 2b's third step): from each
            # copy's own point along its own way, where it is on the part.
            found_cuts = [cut if m is None and not curved else _deep(cut, _everything_from(cut.origin, cut.normal, layout))
                          for cut, m, curved in zip(found_cuts, motions, rounded, strict=True)]  # fmt: skip
        return found_cuts
    standing: list[Instance] = []
    height = height_of(item)
    item = placed_item
    second = _second_of(item, layout, at)  # schema 1.14: how far behind its face it stands, and how much longer
    if second is None:
        return []
    behind, longer = second
    moved = item.get("second") is not None or item.get("start") is not None  # off its face, or on behind it
    whole = _lengthened(item, longer, layout, at) if moved else item
    if whole is None:
        return []
    front = height[0] - (behind - longer) if height is not None else None  # how far it rises out of its face
    start = item.get("start")
    off = mm(start.offset) if isinstance(start, Start) else 0.0  # where its foot is, off its face (schema 1.16)
    if isinstance(start, Start) and height is not None and front is not None and front <= EPS:
        layout.problem("question", at + pointer("start"),
                       f"{item.id} is sunk {-off:g} mm into its face, deeper than it is long ({height[0]:g} mm): it "
                       "doesn't rise out of it. Should it start nearer the face, or be longer?",
                       [start.offset, item.get(height[1])])  # fmt: skip
        return []
    for copy, motion in zip(copies, motions, strict=True):
        inst = copy.instance
        up = _direction_of(inst.normal)
        if up is None:
            layout.issue("unable", at,
                         f"{item.id} would stand at an angle; Forge builds that in a later stage")  # fmt: skip
            return []
        if SOLVE[item.kind].axial and _choice_of(item, "axis") not in (None, up[1]):
            layout.issue("fault", at + pointer("axis"),
                         f"{item.id} stands on a face facing {up}; its axis is {up[1]}")  # fmt: skip
        if height is not None and front is not None and front > copy.room + EPS:
            layout.problem("question", at,
                           f"{item.id} ({front:g} mm) rises past the far wall of the hollow it stands in "
                           f"({copy.room:g} mm)", [item.get(height[1]), *layout.values_of(copy.room_sources)])  # fmt: skip
        host_face = _host_face(inst, layout)
        if moved and not isinstance(host_face, FlatFace):
            layout.issue("fault", at + pointer("second" if item.get("second") is not None else "start"),
                         f"{item.id}'s second direction, or its start off its face, is square to a flat face it stands "
                         "on, or about its own point: not round a side, on a ball or on a cone")  # fmt: skip
            return []
        if behind < -EPS:  # its foot out of the face, its second direction not back to it (schema 1.16)
            back = (f"it goes on only {off + behind:g} mm back towards it" if item.get("second") is not None
                    else "nothing of it goes back to it")  # fmt: skip
            layout.problem("cant", at + pointer("start"),
                           f"{item.id}'s foot is {off:g} mm out of its face, and {back}: it meets nothing made before "
                           "it, and the part would come apart",
                           [*_flatten(start), *_flatten(item.get("second"))])  # fmt: skip
            return []
        if behind > 0.0 and isinstance(host_face, FlatFace) and not _behind_shows(item, inst, host_face, behind,
                                                                                    layout, at):  # fmt: skip
            return []
        base = inst if not moved else replace(inst, origin=tuple(inst.origin[k] - behind * inst.normal[k]
                                                                 for k in range(3)))  # type: ignore[arg-type]  # fmt: skip
        # On a turned item's face, made upright and then moved (its rim, hollowed, takes nothing yet: _hollow).
        layout.motion = motion if getattr(host_face, "local", None) is not None else None
        round_at = None
        if isinstance(host_face, SideFace) and host_face.half is not None:
            way = inst.normal if motion is None else motion.vector(inst.normal)
            around = host_face.frame
            round_at = math.degrees(fs.atan2(sum(way[k] * around.v[k] for k in range(3)),
                                             sum(way[k] * around.u[k] for k in range(3)))) - host_face.middle  # fmt: skip
        standing_as = whole
        if isinstance(host_face, (BallFace, ConeFace)) and inst.face_axes is not None:
            # On a ball's surface or a cone's side, what it runs along named by its copy's own axes (revision 28,
            # step 4's twenty-ninth part: a rib's along, a tab's thickness along).
            standing_as = curved_named(whole, inst.face_axes, host_face.up[1] if isinstance(host_face, BallFace)
                                        else host_face.axis)  # fmt: skip
        try:
            placed = _standing(standing_as, base, up, layout, at, on.item,
                               None if host_face is None else _upright(host_face), copy.depth_sources, max(behind, 0.0),
                               round_at)  # fmt: skip
        finally:
            layout.motion = None
        if moved:
            placed = replace(placed, origin=inst.origin)  # its point on the face, where its foot was
            _behind_closed(item, placed, up, behind, layout)
        if isinstance(_host_face(inst, layout), SideFace):
            _round_footed(item, layout, (item.id, placed.index), up)
        elif isinstance(_host_face(inst, layout), (BallFace, ConeFace)):
            _curved_footed(item, layout, (item.id, placed.index), _host_face(inst, layout), up)
        if motion is not None:
            _moved_faces((item.id, placed.index), motion, layout, item)
            if not _clear_of_the_lean(item, on, placed, motion, layout, at):
                return []
            placed = _moved_instance(placed, motion)
            kept = layout.behind.get((item.id, placed.index))
            if kept is not None:  # what it goes on into behind its face, where it is moved to
                corners = [motion.point((c[0], c[1], c[2])) for c in itertools.product(*zip(kept[0], kept[1], strict=True))]
                layout.behind[(item.id, placed.index)] = (
                    (min(c[0] for c in corners), min(c[1] for c in corners), min(c[2] for c in corners)),
                    (max(c[0] for c in corners), max(c[1] for c in corners), max(c[2] for c in corners)))  # fmt: skip
        standing.append(placed)
    if _stands_into_bore_wall(item, standing, layout, at):
        return []  # what stands on a body in a tube's bore keeps within it (revision 28, step 4's forty-seventh part)
    return standing


def _through_leaning_far(item: Item, cut: Instance, on: On, layout: Layout, at: str) -> float | None:
    """How far along its axis a cut right through a leaning item's far face goes (V2-stage4b-0c.md 3.5, revision 26,
    item 5; place.md, "A leaning item's far face"): through the item's own material, from its point back along its
    axis to the face the item leans on, and on through that face's material as a leaning cut right through it is from
    where its axis meets it (:func:`~forge_spec.lean.through_in`), its outline's reach along the lean and across it
    (a hole's bore's radius both; any other cut's, the box round its outline). None where it can't go (said): the
    material under all it crosses there not the same, or the item leaning on a turned or leaning item's face."""
    assert cut.host is not None
    found = _leaner_under(item, cut, layout)
    leaner = layout.items.get(found[0]) if found is not None else None
    standing = layout.instances.get(found[0], []) if found is not None else []
    host_face = _host_face(standing[found[1]], layout) if found is not None and found[1] < len(standing) else None
    lean = lean_of(leaner, host_face.axes) if leaner is not None and isinstance(host_face, FlatFace) else None
    far = layout.faces.get(cut.host[:2], {}).get(cut.host[2])
    if not isinstance(host_face, FlatFace) or host_face.local is not None or lean is None or not isinstance(far, FlatFace):
        layout.issue("unable", at + pointer("depth"),
                     f"{item.id} goes right through {on.item}'s {on.face} face, and {on.item} leans on a turned or "
                     "leaning item's face: Forge cuts right through a leaning item's far face where it leans on a face "
                     "of the part's own, for now; give it a depth, or go through the next face")  # fmt: skip
        return None
    big_n, n = host_face.frame.n, cut.normal
    square = sum(n[k] * big_n[k] for k in range(3))  # its tilt's cosine
    axis = standing[found[1]].direction if found is not None else None
    if axis is None or sum(n[k] * axis[k] for k in range(3)) < 1.0 - 1e-9:
        layout.issue("unable", at + pointer("depth"),
                     f"{item.id} goes right through what comes down to {found[0] if found else on.item}'s far face at a "
                     "slant to its axis: Forge cuts one right through there along its axis, for now")  # fmt: skip
        return None
    own = sum((cut.origin[k] - host_face.frame.origin[k]) * big_n[k] for k in range(3)) / square
    meets = host_face.frame.on(tuple(cut.origin[k] - own * n[k] for k in range(3)))  # type: ignore[arg-type]
    along, across = _lean_reach(item, cut, far, host_face, lean, layout)
    on_through = through_in(host_face, meets, lean, along, across)
    if on_through is None:
        layout.issue("unable", at + pointer("depth"),
                     f"{item.id} copy {cut.index + 1}, right through leaning {on.item} and on through the face it "
                     "leans on, would come out on more than one far face, or into a hollow and on: Forge cuts a "
                     "leaning cut right through where the material under all it crosses is the same, for now")  # fmt: skip
        return None
    return own + on_through


def _leaner_under(item: Item, cut: Instance, layout: Layout) -> tuple[str, int] | None:
    """The leaning item (and its copy) whose far face the material under a cut's mouth comes down to (revision 26,
    item 5): the item it is cut into, where it is that far face; else what that stands on, or is cut into, down the
    stack (:func:`~forge_spec.geometry.reaches_slant`). None where it comes down to none."""
    assert cut.host is not None
    face = layout.faces.get(cut.host[:2], {}).get(cut.host[2])
    up = _upright(face) if face is not None else None
    if not isinstance(up, FlatFace):
        return None
    origin = cut.local.origin if cut.local is not None else cut.origin
    down = reaches_slant(up, _outline(item, layout, up.axes), *up.frame.on(origin))
    if down is None:
        return None
    item_id, index = cut.host[0], cut.host[1]
    for _ in range(down):
        stands = layout.instances.get(item_id, [])
        host = stands[index].host if index < len(stands) else None
        if host is None:
            return None
        item_id, index = host[0], host[1]
    return item_id, index


def _lean_reach(item: Item, cut: Instance, far: FlatFace, host_face: FlatFace, lean: Lean,
                layout: Layout) -> tuple[float, float]:  # fmt: skip
    """How far a cut on a leaning item's far face reaches from its axis along the item's lean (tipped with it, in that
    face's plane) and across it: a hole's bore's radius both ways; any other cut's, the box round its outline (turned
    with it) along the far face's axes, which the lean runs along one of."""
    bore = layout.diameters.get(item.id)
    if bore is not None:
        return bore / 2, bore / 2
    shape = turned_outline(item, layout, far.axes)
    if shape is not None:
        (l1, l2), (h1, h2) = shape.box()
        half = (max(-l1, h1), max(-l2, h2))
    else:
        parts = _outline(item, layout, far.axes)
        half = (max(abs(p.centre[0]) + p.half[0] for p in parts), max(abs(p.centre[1]) + p.half[1] for p in parts))
    n = cut.normal
    w = tuple(lean.way[0] * host_face.frame.u[k] + lean.way[1] * host_face.frame.v[k] for k in range(3))
    sine = sum(w[k] * n[k] for k in range(3))
    tipped = tuple(w[k] - sine * n[k] for k in range(3))  # along the far face's plane: its length the tilt's cosine
    way = (sum(tipped[k] * far.frame.u[k] for k in range(3)) / lean.c,
           sum(tipped[k] * far.frame.v[k] for k in range(3)) / lean.c)  # fmt: skip
    return abs(way[0]) * half[0] + abs(way[1]) * half[1], abs(way[1]) * half[0] + abs(way[0]) * half[1]


def _out_of_its_host(item: Item, cut: Instance, layout: Layout) -> tuple[tuple[str, int, str], FlatFace, list[Shape]] | None:
    """Where a cut right through a standing item's far face, going on through what the item stands on, comes out of
    that (V2-stage4b-0c.md 3.5, revision 26, item 5): on its host's face across, where the material under the face the
    item stands on is all its host's thickness. The face across's key, the face, and the cut's section there, in the
    part's coordinates along that face's axes: as its mouth, square to it; leaning (a leaning item's far face), drawn
    out along the lean by 1 / cos(tilt), a hole's an ellipse, any other's the box round it. None for any other cut."""
    assert cut.host is not None
    face = layout.faces.get(cut.host[:2], {}).get(cut.host[2])
    up = _upright(face) if face is not None else None
    # Down to a leaning item's far face, it comes out of what that leans on (revision 26, item 5); else out of what the
    # item it is cut into stands on.
    under = _leaner_under(item, cut, layout) if cut.depth is not None else None
    owner, index = under if under is not None else (cut.host[0], cut.host[1])
    stands = layout.instances.get(owner, [])
    if not isinstance(up, FlatFace) or index >= len(stands) or stands[index].host is None:
        return None
    owner_host = stands[index].host
    assert owner_host is not None
    base = _host_face(stands[index], layout)
    if not isinstance(base, FlatFace) or base.local is not None or base.name not in _ACROSS:
        return None
    leaner = layout.items.get(owner) if under is not None else None
    lean = lean_of(leaner, base.axes) if leaner is not None else None
    if lean is not None:
        pass
    elif up.depth_model is None and face is not None and face.local is None \
            and sum(cut.normal[k] * base.frame.n[k] for k in range(3)) >= 1.0 - EPS:  # its far face  # fmt: skip
        parts = _outline(item, layout, up.axes)
        own = abs(sum((up.centre[k] - base.centre[k]) * base.frame.n[k] for k in range(3)))
        if up.most_material_under(parts, up.frame.on(cut.origin)) <= own + EPS:
            return None  # through its own material only (over an overhang, or out into a hollow)
    else:
        return None
    far_key = (owner_host[0], owner_host[1], _ACROSS[base.name])
    far = layout.faces.get(far_key[:2], {}).get(far_key[2])
    if not isinstance(far, FlatFace) or far.local is not None:
        return None
    big_n = far.frame.n
    across = abs(sum((far.centre[k] - base.centre[k]) * big_n[k] for k in range(3)))
    if base.depth_model is not None or base.over is not None or base.less is not None \
            or abs(base.depth_below - across) > EPS:  # fmt: skip
        return None
    n = cut.normal
    t = sum((cut.origin[k] - far.centre[k]) * big_n[k] for k in range(3)) / sum(n[k] * big_n[k] for k in range(3))
    out_at = tuple(cut.origin[k] - t * n[k] for k in range(3))
    a1, a2 = far.axes
    centre = (out_at[_INDEX[a1]], out_at[_INDEX[a2]])
    if lean is None and up.turn == 0.0:
        return far_key, far, _seen(_in_plane(up, out_at, _outline(item, layout, up.axes)),  # type: ignore[arg-type]
                                   turned_outline(item, layout, up.axes), out_at, up.axes, far.axes)  # type: ignore[arg-type]
    if lean is None:  # a turned item's far face: a round mouth as it is, any other by the box round it, turned so
        parts = _outline(item, layout, up.axes)
        if all(p.disc for p in parts):
            return far_key, far, [Shape.disc(centre, max(p.half[0] for p in parts))]
        shape = turned_outline(item, layout, up.axes)
        (l1, l2), (h1, h2) = shape.box() if shape is not None else (
            (min(p.centre[0] - p.half[0] for p in parts), min(p.centre[1] - p.half[1] for p in parts)),
            (max(p.centre[0] + p.half[0] for p in parts), max(p.centre[1] + p.half[1] for p in parts)))  # fmt: skip
        half = (max(-l1, h1), max(-l2, h2))
        c, s = _turn(up.turn)
        h_first = abs(c) * half[0] + abs(s) * half[1]
        h_second = abs(s) * half[0] + abs(c) * half[1]
        return far_key, far, [Shape.rect(centre, (h_first, h_second) if far.axes == up.axes else (h_second, h_first))]
    along, wide = _lean_reach(item, cut, up if face is None else face, base, lean, layout)  # type: ignore[arg-type]
    w = tuple(lean.way[0] * base.frame.u[k] + lean.way[1] * base.frame.v[k] for k in range(3))
    way = (w[_INDEX[a1]], w[_INDEX[a2]])
    if layout.diameters.get(item.id) is not None:
        return far_key, far, [ellipse(along * lean.stretch, wide, way).moved(*centre)]
    half = (along * lean.stretch, wide) if abs(way[0]) > 0.5 else (wide, along * lean.stretch)
    return far_key, far, [Shape.rect(centre, half)]


def _second_of(item: Item, layout: Layout, at: str) -> tuple[float, float] | None:
    """A body's second direction standing on a face (schema 1.14; V2-stage4b-0c.md 3.5, revision 22): how far behind
    the face it stands, and how much longer than its length it is made: (s, s) for a size, (half its length, 0)
    symmetric, (0, 0) for none. None where it can't be (said): leaning, turned in its face or hollowed, for now."""
    second = item.get("second")
    start = item.get("start")
    if second is None and start is None:
        return 0.0, 0.0
    here = at + pointer("second" if second is not None else "start")
    if leaning(item) or _turn_value(item) is not None or item.id in layout.shells:
        layout.issue("unable", here, f"Forge makes a second direction, or a start off its face, of a body standing "
                     f"square to its face, not turned in it, leaning or hollowed, for now: {item.id} is "
                     + ("leaning" if leaning(item) else "turned in it" if _turn_value(item) is not None
                        else "hollowed"))  # fmt: skip
        return None
    if isinstance(second, Through):
        layout.issue("fault", here, f"{item.id}'s second direction is how far it goes on behind its foot, or symmetric: "
                     "through everything is a cut's")  # fmt: skip
        return None
    return _behind(item)


def _behind(item: Item) -> tuple[float, float]:
    """How far behind its face a body standing on one stands, and how much longer than its length it is made, by its
    second direction and its start (schema 1.14, 1.16; :func:`_second_of`, which says where it can't be): (0, 0) for
    neither."""
    second = item.get("second")
    start = item.get("start")
    off = mm(start.offset) if isinstance(start, Start) else 0.0  # where its foot is, off its face (schema 1.16)
    height = height_of(item)
    if (second is None and start is None) or height is None or isinstance(second, Through):
        return 0.0, 0.0
    if isinstance(second, Symmetric):
        return height[0] / 2 - off, 0.0
    if second is None:
        return -off, 0.0
    assert isinstance(second, Value)
    return mm(second) - off, mm(second)


def _lengthened(item: Item, longer: float, layout: Layout, at: str) -> Item | None:
    """A body made ``longer`` than its length behind its foot (a second direction, schema 1.14): its length so much
    more, its section going on as it does in front (a cone's side at its slope, its base so much wider). None where its
    side would meet its axis behind its foot (said)."""
    if longer <= 0.0:
        return item
    height = height_of(item)
    assert height is not None
    value = item.get(height[1])
    assert isinstance(value, Value)
    fields = dict(item.fields)
    fields[height[1]] = Value(Q(height[0] + longer, "mm"), value.provenance)
    base, top = item.get("base_diameter"), item.get("top_diameter")
    if isinstance(base, Value) and isinstance(top, Value):  # a taper: its side at its slope behind its foot too
        wider = mm(base) + (mm(base) - mm(top)) * longer / height[0]
        if wider <= EPS:
            layout.problem("fault", at + pointer("second"),
                           f"{item.id}'s side meets its axis {height[0] * mm(base) / (mm(top) - mm(base)):g} mm behind "
                           f"its foot, short of its second direction ({longer:g} mm)",
                           [item.get("second"), base, top, value])  # fmt: skip
            return None
        fields["base_diameter"] = Value(Q(wider, "mm"), base.provenance)
    return replace(item, fields=fields)


def _behind_shows(item: Item, inst: Instance, face: FlatFace, behind: float, layout: Layout, at: str) -> bool:
    """Whether a body's second direction comes out of what it stands in (schema 1.14): wholly within material the
    same under all its foot, as deep as it goes on or deeper, it changes nothing, and is asked about (False)."""
    if not face.uniform or face.depth_model is not None:
        return True
    # An extrusion's own outline: it has no parts, which every face holds (a fuzz's, its foot half off its face).
    foot = _footing(item) or _outline(item, layout, inst.face_axes or FACE_AXES[_direction_of(inst.normal) or "+z"])
    if not face.holds(foot, face.frame.on(inst.origin)) or behind > face.depth_below + EPS:
        return True
    start = item.get("start")
    if isinstance(start, Start):  # sunk into its face (schema 1.16), or going on behind it
        layout.problem("question", at + pointer("start"),
                       f"{item.id} goes on {behind:g} mm into its face, all within the {face.depth_below:g} mm of "
                       "material under it, which it changes nothing in: should it come out of the far side, or start "
                       "at the face?", [start.offset, *_flatten(item.get("second")),
                                        *layout.values_of(face.depth_sources)])  # fmt: skip
        return False
    layout.problem("question", at + pointer("second"),
                   f"{item.id} goes on {behind:g} mm behind its foot, all within the {face.depth_below:g} mm of material "
                   "under it, which it changes nothing in: should it come out of the far side, or stop at the face?",
                   [item.get("second"), *layout.values_of(face.depth_sources)])  # fmt: skip
    return False


#: Why the faces of a body with a second direction, but its far face, take nothing yet.
_BEHIND_FACES = (
    "{} goes on behind the face it stands on (its second direction): its sides and its far end behind take nothing "
    "yet, only its far face"
)


def _behind_closed(item: Item, placed: Instance, up: str, behind: float, layout: Layout) -> None:
    """A body with a second direction (schema 1.14): every face of it but its far face closed for now (its sides run
    on behind the face it stands on, through what is there); and the box round what it goes on into behind the face
    kept (:attr:`Layout.behind`)."""
    key = (item.id, placed.index)
    far = up if up in KINDS[item.kind].faces else "+end"
    for name in KINDS[item.kind].faces:
        if name != far and not name.startswith("inner "):  # its far end behind is joined to nothing now
            layout.close(key, name, "unable", _BEHIND_FACES.format(item.id))
    if placed.lo is None or placed.hi is None or behind <= 0.0:
        return
    n = placed.normal
    k = max(range(3), key=lambda j: abs(n[j]))  # it stands square to its face, along one of the part's axes
    level = placed.origin[k]
    lo, hi = list(placed.lo), list(placed.hi)
    if n[k] > 0:
        hi[k] = level
    else:
        lo[k] = level
    layout.behind[key] = ((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))


def _clear_of_the_lean(item: Item, on: On, placed: Instance, motion: Rigid, layout: Layout, at: str) -> bool:
    """What stands on a leaning box's side stays clear of the face the box leans on (V2-stage4b-0c.md 3.3, step 5's
    sides): every corner of the box round it, as it stands upright on the side and moved with the box, is over that
    face's plane. Whether it is (False: it is asked about)."""
    host_item = layout.items.get(on.item)
    if host_item is None or not leaning(host_item) or placed.lo is None or placed.hi is None:
        return True
    index = placed.host[1] if placed.host is not None else 0
    leaner = next((c for c in layout.instances.get(on.item, []) if c.index == index and c.host is not None), None)
    plane = layout.faces.get(leaner.host[:2], {}).get(leaner.host[2]) if leaner is not None and leaner.host else None
    if not isinstance(plane, FlatFace):
        return True
    n, o = plane.frame.n, plane.frame.origin
    lo, hi = placed.lo, placed.hi
    corners = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    low = math.inf
    for c in corners:
        q = motion.point(c)
        low = min(low, (q[0] - o[0]) * n[0] + (q[1] - o[1]) * n[1] + (q[2] - o[2]) * n[2])
    if low > EPS:
        return True
    layout.problem("question", at, f"{item.id} reaches down to the face {on.item} leans on, {-low:g} mm past it: "
                   "should it be shorter, or stand higher up the side?",
                   [*_item_values(item, "height", "length"), *_place_values(item)])  # fmt: skip
    return False


def _deep(cut: Instance, depth: float) -> Instance:
    """A cut's copy as deep as ``depth``, and the upright one it was placed as, where it was moved."""
    return replace(cut, depth=depth, local=None if cut.local is None else replace(cut.local, depth=depth))


def _then(outer: Rigid | None, inner: Rigid | None) -> Rigid | None:
    """``inner``, then ``outer``: a copy's own turn round a side (item 3b), then its host's motion onto the part."""
    if inner is None:
        return outer
    return inner if outer is None else outer.after(inner)


def _moved_instance(inst: Instance, motion: Rigid | None) -> Instance:
    """A copy placed upright on a face of a turned item's, moved by that item's motion (1b's third move, step 2)."""
    if motion is None:
        return inst
    lo, hi = motion.box(inst.lo, inst.hi) if inst.lo is not None and inst.hi is not None else (None, None)
    return replace(inst, origin=motion.point(inst.origin), normal=motion.vector(inst.normal), lo=lo, hi=hi,
                   direction=None if inst.direction is None else motion.vector(inst.direction), frame=motion,
                   local=inst)  # fmt: skip


def _moved_faces(key: tuple[str, int], motion: Rigid, layout: Layout, item: Item) -> None:
    """A copy's faces found upright, moved by its motion: a flat face's centre moved, a round side kept upright (step 5.2),
    each with the motion onto the part."""
    faces = layout.faces.get(key, {})
    for name, face in list(faces.items()):
        if isinstance(face, FlatFace):
            faces[name] = _moved(face, motion)
        else:
            faces[name] = replace(face, local=motion if face.local is None else motion.after(face.local))


@dataclass(frozen=True)
class _Host:
    """A kind of face items are put on (item 3a's placeable face): how an item's copies are placed on one, and what is
    checked of each copy once it is numbered. Today's two: a flat face and a round side."""

    copies: Callable[
        [Item, Face, tuple[str, int, str], int, Layout, str, int], list[_Copy]
    ]
    numbered: Callable[
        [Item, Instance, Face, tuple[str, int, str], _Copy, Layout, str], None
    ]


def _flat_copies(item: Item, face: Face, host: tuple[str, int, str], host_count: int, layout: Layout, at: str,
                 first: int) -> list[_Copy]:  # fmt: skip
    assert isinstance(face, FlatFace)
    return _flat_instances(item, face, host, host_count, layout, at, first)


def _flat_numbered(item: Item, placed: Instance, face: Face, host: tuple[str, int, str], copy: _Copy, layout: Layout,
                   at: str) -> None:  # fmt: skip
    """What stands over an opening, and a pocket's floor: turned with a turned face (schema 1.4)."""
    assert isinstance(face, FlatFace)
    if not SOLVE[item.kind].lettered:
        _check_over_openings(item, placed, _in_its_axes(item, face), host, layout, at)
    item = layout.items[item.id]  # as placed
    key = (item.id, placed.index)
    if turned_outline(item, layout, face.part_axes) is not None:
        if SOLVE[item.kind].cut:  # a standing one's faces are its standing's (_standing_turned)
            _turned_floor(item, placed, face, copy, layout)
        return
    SOLVE[item.kind].floor(item, placed, face, copy.material, key, layout)
    if face.turn != 0.0:
        faces = layout.faces.get(key, {})
        for name, found in list(faces.items()):
            if isinstance(found, FlatFace):
                faces[name] = replace(found, turn=face.turn, turn_sources=face.turn_sources)


def _turned_floor(item: Item, placed: Instance, face: FlatFace, copy: _Copy, layout: Layout) -> None:
    """A turned pocket's floor (schema 1.4): turned with it, the material under its face less its depth under it: where
    its face has the same material under all of it, that; on any other flat face, what is under its face there, read in
    its face's axes (:class:`Less`'s ``turn``: V2-stage4b-0c.md 3.5, revision 26, item 6). A turned cut's other faces
    are closed."""
    key = (item.id, placed.index)
    layout.faces.setdefault(key, {})
    SOLVE[item.kind].floor(item, placed, face, copy.material, key, layout)
    turn = _turn_value(item)
    for name in KINDS[item.kind].faces:
        found = layout.faces[key].get(name)
        if isinstance(found, FlatFace) and turn is None:  # unturned, an outline of its own (a hexagonal pocket's)
            if face.turn != 0.0:
                layout.faces[key][name] = replace(found, turn=face.turn, turn_sources=face.turn_sources)
        elif isinstance(found, FlatFace) and face.uniform and turn is not None:
            layout.faces[key][name] = replace(found, less=None, turn=degrees(turn), turn_sources=((item.id, "place"),))
        elif isinstance(found, FlatFace) and found.less is not None and turn is not None:
            layout.faces[key][name] = replace(found, less=replace(found.less, turn=degrees(turn) - face.turn),
                                              turn=degrees(turn), turn_sources=((item.id, "place"),))  # fmt: skip
        elif name not in layout.closed.get(key, {}):
            layout.close(key, name, "unable", _TURNED_FACES.format(item.id))


def _side_copies(item: Item, face: Face, host: tuple[str, int, str], host_count: int, layout: Layout, at: str,
                 first: int) -> list[_Copy]:  # fmt: skip
    assert isinstance(face, SideFace)
    return _side_instances(item, face, host, layout, at, first)


def _nothing_more(item: Item, placed: Instance, face: Face, host: tuple[str, int, str], copy: _Copy, layout: Layout,
                  at: str) -> None:  # fmt: skip
    return None


def _side_numbered(item: Item, placed: Instance, face: Face, host: tuple[str, int, str], copy: _Copy, layout: Layout,
                   at: str) -> None:  # fmt: skip
    """A pocket's floor round a side (pocket.md, "Round a side"; V2-stage4b-0c.md 3.5, revision 28, step 4): flat, its
    depth in from the plane touching the side along the line through its point, the material under it read along each
    line square to it through the side's section (:class:`~forge_spec.geometry.Across`), the same all along the axis,
    falling away round it. Made as with its point at the side's frame's first axis's angle (out of a bore, half a turn
    round), where its outline's first axis round the side is a frame axis's way, then turned with the side about its
    axis by the rest, as a turned item's faces are moved. A hollowed body's side is bored only along its hollow (its
    inner side's stretch). Where its floor is some over a tube's bore and some past it (round the side or along it),
    it takes things, right through only where all of it is over the bore or all past it (revision 28, step 4's
    twenty-eighth part: :func:`~forge_spec.geometry.across_astride`, said where the copies are found). Up to a face
    round the side of what stands on a turned or leaning item's face, as deep as from where it is moved to (found so,
    :func:`_curved_up_to`: its forty-eighth part). Into a round-ended tab's end, across the tab's section, to its
    sides or its foot (its forty-ninth part: right through where some of it would go on down the tab, said where the
    copies are found). Round a hollowed body's side whose hollow isn't round it takes nothing (a guard)."""
    if not SOLVE[item.kind].cut or not KINDS[item.kind].faces:
        return  # what stands round a side has its faces (_round_footed); no other cut has any
    assert isinstance(face, SideFace)
    key = (item.id, placed.index)
    hollow = layout.faces.get((host[0], host[1]), {}).get("inner side") if host[0] in layout.shells else None
    if host[0] in layout.shells and face.outward and not isinstance(hollow, SideFace):
        where = "a hollowed body's side"
        for name in KINDS[item.kind].faces:
            layout.close(key, name, "unable", f"{item.id}'s {name}, cut into {where}, takes nothing, for now")
        return
    frame = face.frame
    a, n = frame.n, placed.normal
    out = n if face.outward else (-n[0], -n[1], -n[2])  # the way out of the axis at its point
    angle = math.degrees(fs.atan2(sum(out[k] * frame.v[k] for k in range(3)),
                                  sum(out[k] * frame.u[k] for k in range(3))))  # fmt: skip
    base = 0.0 if face.outward else 180.0  # where its outline's first axis, a x n, is the frame's second axis's way
    along = sum((placed.origin[k] - frame.origin[k]) * a[k] for k in range(3)) - face.length / 2
    upright = face.frame_at(_turn(base), along)
    if face.half is not None:
        # Into a round-ended tab's end (revision 28, step 4's forty-ninth part): across the tab's section, the half-disc
        # and the strip behind it to its foot, read from where the plane touches it, so far round from its half's middle.
        model = Across(0.0, face.radius, 0.0, True, None, half=angle - face.middle, behind=face.behind)
    elif face.outward:
        inner = 0.0 if face.wall >= 2 * face.radius - EPS else face.radius - face.wall
        span: tuple[float, float] | None = None
        if isinstance(hollow, SideFace):  # bored only along its hollow, from its point
            here = sum((hollow.upright().frame.origin[k] - frame.origin[k]) * a[k] for k in range(3))
            span = (here - (along + face.length / 2), here + hollow.length - (along + face.length / 2))
        model = Across(0.0, face.radius, inner, True, span)
    else:
        model = Across(0.0, face.radius + face.wall, face.radius, False)
    u, _ = face.reference
    v = next(x for x in "xyz" if x not in (u, face.axis))
    plane = FlatFace("plane", upright.origin, "+" + u, (v, face.axis), "rect", (face.radius, face.length / 2),
                     depth_below=model.at(0.0), depth_model=model, depth_sources=face.depth_sources)  # fmt: skip
    material = model.least(*_across_run(_outline(item, layout, plane.axes), 0.0, 0.0))
    SOLVE[item.kind].floor(item, replace(placed, origin=upright.origin, normal=upright.n), plane, material, key, layout)
    floor = layout.faces.get(key, {}).get("bottom")
    if not isinstance(floor, FlatFace):
        return  # through, or as deep as the material: it has none (said)
    if abs(math.remainder(angle - base, 360.0)) > EPS:
        layout.faces[key]["bottom"] = _moved(floor, Rigid.turn_about(frame.origin, a, *_turn(angle - base)))


def _ball_numbered(item: Item, placed: Instance, face: Face, host: tuple[str, int, str], copy: _Copy, layout: Layout,
                   at: str) -> None:  # fmt: skip
    """A pocket's floor on a ball's or a dome's surface (pocket.md, "On a ball's surface"; V2-stage4b-0c.md 3.5,
    revision 28, step 4's twenty-third part): flat, its depth in from the plane touching the ball at its point, square
    to its radius there; made as at the ball's pole, then moved down to its latitude and round its pole with it, as a
    turned item's faces are. The material under that plane is held as the least along its axis over all its outline
    (:func:`_ball_under`, as under the far face of what stands there), the floor's that less its depth."""
    if not SOLVE[item.kind].cut or not KINDS[item.kind].faces:
        return  # what stands on a ball has its faces (_curved_footed); no other cut has any
    assert isinstance(face, BallFace)
    meridian, east = _REFERENCE[face.up[1]]
    material = _ball_under(item, face, layout)
    plane = FlatFace("plane", placed.origin, face.up, (east, meridian), "disc", (face.radius, face.radius),
                     depth_below=material, depth_sources=face.depth_sources)  # fmt: skip
    key = (item.id, placed.index)
    SOLVE[item.kind].floor(item, placed, plane, material, key, layout)
    floor = layout.faces.get(key, {}).get("bottom")
    if isinstance(floor, FlatFace) and floor.axes != FACE_AXES[face.up]:
        # Named along the part's axes for its way, as every face facing that way is (FACE_AXES: what stands on it
        # shares them): its pocket's length round the pole runs along the second of them there.
        layout.faces[key]["bottom"] = _seen_swapped(floor)


def _seen_swapped(face: FlatFace) -> FlatFace:
    """A flat face named along its two axes the other way round: the same face, its sizes, its corners, its outline and
    where it is measured on what it is cut into swapped with them."""
    c = face.corners
    less = face.less
    if less is not None:
        less = replace(less, base=_seen_swapped(less.base), at=(less.at[1], less.at[0]))
    model = face.depth_model
    model = replace(model, second=not model.second) if isinstance(model, Across) else model
    return replace(face, axes=(face.axes[1], face.axes[0]), half=(face.half[1], face.half[0]),
                   corners=(c[0], c[3], c[2], c[1]), axis_sources=(face.axis_sources[1], face.axis_sources[0]),
                   profile=None if face.profile is None else face.profile.swapped(),
                   drawn_about=None if face.drawn_about is None else (face.drawn_about[1], face.drawn_about[0]),
                   less=less, depth_model=model)  # fmt: skip


def _cone_numbered(item: Item, placed: Instance, face: Face, host: tuple[str, int, str], copy: _Copy, layout: Layout,
                   at: str) -> None:  # fmt: skip
    """A pocket's floor on a cone's side (pocket.md, "On a cone's side"; V2-stage4b-0c.md 3.5, revision 28, step 4's
    twenty-fourth part): flat, its depth in from the plane touching the side along its slope through its point; made
    as at the frame axis at or below its angle, on the plane square to the radius there, then leaned with the slope
    and turned round the axis with it, as what stands there is. The material under that plane is held as the least a
    cut of its outline's reach along the normal there meets (``ConeFace.material_under``), the floor's that less its
    depth."""
    if not SOLVE[item.kind].cut or not KINDS[item.kind].faces:
        return  # what stands on a cone has its faces (_curved_footed); no other cut has any
    assert isinstance(face, ConeFace)
    up = _direction_of(placed.normal)
    assert up is not None and placed.face_axes is not None
    plane = FlatFace("plane", placed.origin, up, placed.face_axes, "disc", (face.radius_at(0.0), face.radius_at(0.0)),
                     depth_below=copy.material, depth_sources=face.depth_sources)  # fmt: skip
    SOLVE[item.kind].floor(item, placed, plane, copy.material, (item.id, placed.index), layout)


def _ball_copies(item: Item, face: Face, host: tuple[str, int, str], host_count: int, layout: Layout, at: str,
                 first: int) -> list[_Copy]:  # fmt: skip
    assert isinstance(face, BallFace)
    return _ball_instances(item, face, host, layout, at, first)


def _cone_copies(item: Item, face: Face, host: tuple[str, int, str], host_count: int, layout: Layout, at: str,
                 first: int) -> list[_Copy]:  # fmt: skip
    assert isinstance(face, ConeFace)
    return _cone_instances(item, face, host, layout, at, first)


#: Each kind of face an item can be put on, by its class.
_HOSTS: Mapping[type, _Host] = {
    FlatFace: _Host(_flat_copies, _flat_numbered),
    SideFace: _Host(_side_copies, _side_numbered),
    BallFace: _Host(_ball_copies, _ball_numbered),
    ConeFace: _Host(_cone_copies, _cone_numbered),
}


def _host_face(inst: Instance, layout: Layout) -> Face | None:
    if inst.host is None:
        return None
    item_id, index, name = inst.host
    return layout.faces.get((item_id, index), {}).get(name)


def _curved_footed(item: Item, layout: Layout, key: tuple[str, int], face: Face | None, up: str) -> None:
    """A boss or a post standing on a ball's surface or a cone's side (item 3b's second and third steps). On a ball's
    or a dome's surface its far face takes things (V2-stage4b-0c.md 3.5, revision 28, step 1): placed on as at the
    ball's pole, then moved, the material under it the least along its axis over all of it, its own height and the
    ball's (each kind's ``under_far``, :func:`_ball_under`). Its sides from its point out take things (step 3), a
    tube's bore (its forty-fifth part), and a ball's or a dome's surface and a cone's side, as standing on a face (its
    forty-fourth and forty-fifth parts: :func:`_stood_surface`); its other faces, none (a guard)."""
    where = "a cone's side" if isinstance(face, ConeFace) else "a ball's surface"
    up = up if isinstance(face, (BallFace, ConeFace)) else ""  # as it stands placed on, before it is moved
    far = SOLVE[item.kind].far_face(up) if up else None
    for name in list(layout.faces.get(key, {})):
        found = layout.faces[key][name]
        if up and name == far and isinstance(found, FlatFace):
            # On a cone's side, its own height alone (revision 28, step 2): what of the cone is under it is a later
            # step's depth by geometry. Hollowed, its wall alone, over the hollow (its thirty-sixth part). A cone wider
            # at its top than its base, its own falling away past its base, as on a flat face (its forty-first part).
            if item.id not in layout.shells:
                extra = _ball_under(item, face, layout) if isinstance(face, BallFace) else 0.0
                under = SOLVE[item.kind].under_far(item, extra)
                # A revolution's its outline's own, line by line, ``extra`` more where the line runs right down
                # through it (a knob's over its stem, not its overhang).
                model = (found.depth_model if isinstance(found.depth_model, Taper)
                         else replace(found.depth_model, extra=extra) if isinstance(found.depth_model, TurnedDepth)
                         else None)  # fmt: skip
                layout.faces[key][name] = replace(found, depth_below=under, depth_model=model, over=None, less=None)
            continue
        if up and _clear_sides(found, up):
            continue  # its sides from its point out, clear of what it stands on where its foot follows the curve
        if _stood_surface(found) or name.startswith("inner "):
            continue  # hollowed, its inside as on a flat face (its forty-sixth part)
        layout.close(key, name, "unable", f"{item.id} stands on {where}: its faces take nothing, for now")



def _clear_sides(face: Face, up: str) -> bool:
    """Whether a face is a side of what stands round a side or on a ball, from its point out along ``up`` (its box's,
    or a boss's round side), wholly clear of what it stands on where its foot follows the curve below it (revision 28,
    step 3); a tube's bore so too (its forty-fifth part: a cut out of it, out through the wall, keeps to its length
    from its point out, where the wall's outside is clear of what it stands on)."""
    return (isinstance(face, FlatFace) and up[1] in face.axes) or (
        isinstance(face, SideFace) and face.axis == up[1] and face.half is None)


def _stood_surface(face: Face) -> bool:
    """Whether a face of what stands round a side, on a ball or on a cone is a ball's or a dome's surface (revision 28,
    step 4's forty-fourth part), or a cone's side (its forty-fifth part): it takes things as standing on a face,
    placed on as it stands upright, then moved with it (its ``local``); a ball's above its equator (it is
    ``standing``: a ball's lower half, a dome's carried foot, in what it stands on), a cone's along it from its foot
    (``joined``); nothing right through it on through what it stands on (no flat face: ``_through_standing_dome``,
    ``_through_standing_cone``)."""
    return (isinstance(face, BallFace) and face.standing) or (isinstance(face, ConeFace) and face.joined is not None)


def _bore_stood_in(host: tuple[str, int, str], layout: Layout) -> tuple[str, SideFace] | None:
    """The bore, or a hollow's inside, the body an item is on stands in (``host``, the face it is on), and whose it is:
    where the body stands round no inward side, none."""
    placed = layout.instances.get(host[0], [])
    body = placed[host[1]] if host[1] < len(placed) else None
    side = _host_face(body, layout) if body is not None else None
    if body is None or body.host is None or not isinstance(side, SideFace) or side.outward:
        return None
    return body.host[0], side


def _into_bore_wall(item: Item, host: tuple[str, int, str], ends: Sequence[tuple[Vec, float]], layout: Layout,
                    at: str, values: Sequence[object]) -> bool:
    """Whether what stands on, or is cut into, a body standing in a tube's bore (or a hollow's inside) runs into that
    bore's wall, and if so says so (V2-stage4b-0c.md 3.5, revision 28, step 4's forty-seventh part; place.md, "Round a
    side"): the wall rises round it from where the body stands, where a rod's side falls away. ``ends``: points of it
    where the part has them, each with how far it reaches round its axis there, a line of them round it; the bore
    being convex, the whole of it is in the bore when every one of them is, that far off the bore's axis and more
    clear of its wall."""
    found = _bore_stood_in(host, layout)
    if found is None:
        return False
    tube, side = found
    start, way = side.start, _dir("+" + side.axis)
    if side.local is not None:
        start, way = side.local.point(start), side.local.vector(way)
    for point, spread in ends:
        off = tuple(point[k] - start[k] for k in range(3))
        along = sum(off[k] * way[k] for k in range(3))
        out = math.sqrt(max(sum((off[k] - along * way[k]) * (off[k] - along * way[k]) for k in range(3)), 0.0))
        if out + spread >= side.radius - EPS:
            layout.problem("question", at,
                           f"{item.id}, on {host[0]} in {tube}'s {side.name} (\u00d8{2 * side.radius:g} mm), runs into "
                           "its wall", [*values, *layout.values_of(side.radius_sources)])  # fmt: skip
            return True
    return False


def _stands_into_bore_wall(item: Item, placed: Sequence[Instance], layout: Layout, at: str) -> bool:
    """Whether what stands on a body standing in a tube's bore runs into that bore's wall (:func:`_into_bore_wall`):
    the corners of its box as it stands upright, where the part has them, its foot carried into what it stands on
    with it (the box is convex)."""
    height = height_of(item)
    values = [*_item_values(item, *_outline_fields(item)), *([item.get(height[1])] if height is not None else []),
              *_place_values(item)]  # fmt: skip
    for inst in placed:
        kept = inst.local if inst.local is not None and inst.frame is not None else inst
        if inst.host is None or kept.lo is None or kept.hi is None:
            continue
        lo, hi = list(kept.lo), list(kept.hi)
        up = _direction_of(kept.normal)
        sag = _foot_sag(item, inst, layout)
        if up is not None and sag > 0.0:  # its foot, following the curve back past its point (as the judge has it)
            k = "xyz".index(up[1])
            if up[0] == "+":
                lo[k] -= sag
            else:
                hi[k] += sag
        corners = [(c[0], c[1], c[2]) for c in itertools.product(*zip(lo, hi, strict=True))]
        if inst.frame is not None and inst.local is not None:
            corners = [inst.frame.point(c) for c in corners]
        if _into_bore_wall(item, inst.host, [(c, 0.0) for c in corners], layout, at, values):
            return True
    return False


def _foot_sag(item: Item, inst: Instance, layout: Layout) -> float:
    """How far the foot of what stands on a ball's surface or a cone's side follows the curve back past its point,
    out of what it stands on: on a ball, to its curve under the foot's farthest reach; on a cone, twice as far as the
    side falls away under it, at its narrowest under the foot (place.md; forge_checks.place._curve_sag). A dome on a
    ball standing in a tube's bore, its foot's rim there in the bore's wall, was asked about by the judge alone
    (V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fifth part)."""
    face = layout.faces.get(inst.host[:2], {}).get(inst.host[2]) if inst.host is not None else None
    fall = _curve_fall(item, inst, layout)
    return 2 * fall if isinstance(face, ConeFace) else fall


def _curve_fall(item: Item, inst: Instance, layout: Layout, *, round_it: bool = False) -> float:
    """How far a ball's surface or a cone's side falls away from the plane touching it at an item's point under its
    outline's farthest reach: on a ball, to its curve there; on a cone, round it, at its narrowest under the outline
    (:func:`~forge_spec.geometry.cone_sag`), under its reach round it alone with ``round_it`` (the side doesn't fall
    away along its slope); 0 on any other face. What stands there follows the curve back past its point
    (:func:`_foot_sag`); a cut's wall there is its depth less this high, where it is lowest."""
    face = layout.faces.get(inst.host[:2], {}).get(inst.host[2]) if inst.host is not None else None
    if not isinstance(face, (BallFace, ConeFace)):
        return 0.0
    across = _reach_there(item, inst, face, layout)
    if isinstance(face, BallFace):
        r = face.radius
        return r - math.sqrt(max(r * r - across * across, 0.0))
    axis = face.axis
    axes = inst.face_axes or (face.reference[0], axis)
    round_half, half = bbox(_standing_outline(curved_named(item, axes, axis), layout, axes))
    across = round_half if round_it else across
    frame, lc = face.frame, face.lean[0]
    along = sum((inst.origin[k] - frame.origin[k]) * frame.n[k] for k in range(3)) - face.length / 2
    narrowest = min(face.radius_at(along - half * lc), face.radius_at(along + half * lc))
    return cone_sag(face, narrowest, across)


def _ball_under(item: Item, face: BallFace, layout: Layout) -> float:
    """The least material under the plane touching a ball's or a dome's surface at an item's point, along its axis
    over all its outline (``rho`` the farthest it reaches from its point): ``R + sqrt(R^2 - rho^2)`` through a free
    ball, ``R + min(-rho cot(latitude), sqrt(R^2 - rho^2))`` through a dome or a ball seated in what it stands on
    (``R`` at its pole), ``R - (R - t)`` to a hollowed one's hollow (each kind's ``under_far``; a pocket's floor there,
    less its depth)."""
    r = face.radius
    if face.inner > 0.0:  # hollowed: to its hollow, on its axis first (revision 28, step 4)
        return r - face.inner
    rho = reach(_standing_outline(item, layout, FACE_AXES[face.up]))
    far_side = math.sqrt(max(r * r - rho * rho, 0.0))
    if not (face.dome or face.standing):
        return r + far_side
    place = _place_of(item)
    latitude = degrees(place.latitude) if place is not None and place.latitude is not None else 90.0
    if latitude >= 90.0 - EPS:
        return r
    c, s = _turn(latitude)
    return r + min(-rho * c / s, far_side)


def _through_curved_far(item: Item, cut: Instance, layout: Layout, at: str) -> float | None:
    """How far a cut right through the far face of a boss or a post standing on a ball's surface or a cone's side goes,
    from its point where it is moved to (V2-stage4b-0c.md 3.5, revision 28, step 4's twenty-first part; place.md, "On
    a ball's surface"): on the item's axis, through its own height to the surface where it stands and on through the
    ball or the cone as a hole there along that axis goes, as wide as the cut reaches round its point: through a free
    ball, across it, ``2R``; through a dome, out of its flat face, ``R + r cot(latitude)``; through a dome or a ball
    standing on a flat face, on through that (:func:`_through_standing_dome`); through a cone, out of its far side or
    a free end (``ConeFace.through``), or on through the end it stands on (:func:`_through_standing_cone`). None
    where it can't go (said): on another face, or a face of what stands on that, or off the item's axis."""
    assert cut.host is not None
    stood_id, index, _ = cut.host
    stands = layout.instances.get(stood_id, [])
    stood = stands[index] if index < len(stands) else None
    curved = _host_face(stood, layout) if stood is not None else None
    if stood is None or stood.host is None or not isinstance(curved, (BallFace, ConeFace)) or curved.local is not None:
        layout.issue("unable", at + pointer("depth"),
                     f"{stood_id} stands on what stands on a ball's surface or a cone's side, or on a moved one: Forge "
                     "cuts right through the far face of a boss or a post standing on one itself, for now")  # fmt: skip
        return None
    n = stood.normal
    square = sum(cut.normal[k] * n[k] for k in range(3))
    off = tuple(cut.origin[k] - stood.origin[k] for k in range(3))
    along = sum(off[k] * n[k] for k in range(3))
    aside = math.sqrt(max(sum(x * x for x in off) - along * along, 0.0))
    if square < 1.0 - EPS or aside > EPS:
        layout.issue("unable", at + pointer("depth"),
                     f"{item.id} goes right through {stood_id} off its axis, or through a face of it but its far face: "
                     f"Forge cuts right through the far face of what stands on a ball's surface or a cone's side on "
                     "its axis, for now")  # fmt: skip
        return None
    radius = layout.diameters.get(item.id)
    radius = radius / 2 if radius is not None else _farthest(item, layout, ("x", "y"), _outline(item, layout, ("x", "y")))
    if isinstance(curved, ConeFace):
        frame = curved.frame
        height = sum((stood.origin[k] - frame.origin[k]) * frame.n[k] for k in range(3))
        radial = tuple(stood.origin[k] - frame.origin[k] - height * frame.n[k] for k in range(3))
        angle = math.degrees(fs.atan2(sum(radial[k] * frame.v[k] for k in range(3)),
                                      sum(radial[k] * frame.u[k] for k in range(3))))  # fmt: skip
        mid = height - curved.length / 2
        if curved.hollow is not None:  # hollowed: into its hollow all across (revision 28, step 4's twenty-fifth part)
            if not curved.into_hollow(mid, radius):
                layout.issue("unable", at + pointer("depth"),
                             f"{item.id} right through {stood_id} would meet an end's wall of {stood.host[0]}'s hollow "
                             "before the hollow: Forge cuts right through the far face of what stands on a hollowed "
                             "cone's side into its hollow, for now")  # fmt: skip
                return None
            return along + curved.hollow_through(mid, radius)
        deep, low, high = curved.through(mid, radius)
        if (curved.joined == "start" and low < EPS) or (curved.joined == "end" and high > curved.length - EPS):
            found = _through_standing_cone(item, curved, stood.host, [curved.frame_at(_turn(angle), mid)], radius,
                                           layout, at)  # fmt: skip
            if found is None:
                return None
            deep = found[0]
        return along + deep
    frame = curved.frame
    sine = sum((stood.origin[k] - frame.origin[k]) * frame.n[k] for k in range(3)) / curved.radius
    if curved.inner > 0.0:  # hollowed: into its hollow all across, as a hole right through its wall there goes
        # (revision 28, step 4's twenty-second part)
        latitude = math.degrees(fs.asin(max(-1.0, min(1.0, sine))))
        if not curved.into_hollow(radius, latitude):
            layout.issue("unable", at + pointer("depth"),
                         f"{item.id} right through {stood_id} would meet the floor of {stood.host[0]}'s hollow, or "
                         "the wall over it, before the hollow: Forge cuts right through the far face of what stands on "
                         "a hollowed ball's surface into its hollow, for now")  # fmt: skip
            return None
        return along + curved.radius - math.sqrt(curved.inner * curved.inner - radius * radius)
    if curved.standing:
        found = _through_standing_dome(item, curved, stood.host, [(stood.origin, n)], radius, layout, at)
        return None if found is None else along + found[0]
    if curved.dome:  # its point above the rim, its latitude's sine more than nothing (its foot is on the dome)
        return along + curved.radius + radius * math.sqrt(max(1.0 - sine * sine, 0.0)) / max(sine, EPS)
    return along + 2 * curved.radius


def _stands_on_a_ball(item_id: str, layout: Layout) -> bool:
    """Whether an item stands on a ball's or a dome's surface or a cone's side, or on what stands there (revision 28,
    steps 1 and 2)."""
    seen: set[str] = set()
    while item_id not in seen:
        seen.add(item_id)
        copies = layout.instances.get(item_id, [])
        host = copies[0].host if copies else None
        if host is None:
            return False
        if isinstance(_host_face(copies[0], layout), (BallFace, ConeFace)):
            return True
        item_id = host[0]
    return False


def _touching_plane(face: SideFace, inst: Instance, up: str, axes: tuple[str, str], layout: Layout, host: str | None,
                    round_at: float | None) -> FlatFace:  # fmt: skip
    """The plane touching a side along the line through a standing item's point, its axes named as the item's far face's,
    and the material under it, line by line across the side's section (:class:`~forge_spec.geometry.Across`): what is
    under that far face besides the item's own (frame.md, "The material under a face"). A hole right through a boss on
    a tube's side, taken as deep as the wall is at the boss's axis, stopped short of the bore either side of it, a
    skin 0.11 mm thick left at the edge of one 5 mm across in a bore 58 across (a fuzz's: V2-stage4b-0c.md 3.5,
    revision 28, step 4's seventy-eighth part)."""
    model = Across(0.0, face.radius + face.wall, face.radius, False)
    second = axes[0] == face.axis
    if face.half is not None:
        # Into a round-ended tab's end: so far round from its middle, the way the face's axis round it runs.
        n, v = _axis_vec(up[1]), _axis_vec(axes[1] if second else axes[0])
        n = n if up[0] == "+" else (-n[0], -n[1], -n[2])
        a = face.frame.n
        around = sum((a[(k + 1) % 3] * n[(k + 2) % 3] - a[(k + 2) % 3] * n[(k + 1) % 3]) * v[k] for k in range(3))
        model = Across(0.0, face.radius, 0.0, True, None, half=math.copysign(1.0, around) * (round_at or 0.0),
                       behind=face.behind)  # fmt: skip
    elif face.outward:
        inner = 0.0 if face.wall >= 2 * face.radius - EPS else face.radius - face.wall
        hollow = (layout.faces.get((inst.host[0], inst.host[1]), {}).get("inner side")
                  if inst.host is not None and host in layout.shells else None)  # fmt: skip
        span: tuple[float, float] | None = None
        if isinstance(hollow, SideFace):  # bored only along its hollow, from its point
            start = hollow.upright().start["xyz".index(face.axis)] - inst.origin["xyz".index(face.axis)]
            span = (start, start + hollow.length)
        model = Across(0.0, face.radius, inner, True, span)
    half = (face.radius, face.length)
    return FlatFace("plane", inst.origin, up, axes, "rect", (half[1], half[0]) if second else half,
                    depth_below=model.at(0.0), depth_model=replace(model, second=second),
                    depth_sources=face.depth_sources)  # fmt: skip


def _round_footed(item: Item, layout: Layout, key: tuple[str, int], up: str) -> None:
    """A feature standing round a side: its far face and its flat sides take things (place.md, "Round a side").

    Its box stays the box from its point, as its height is measured, and its
    flat sides are that box's: from its point out, wholly clear of the side
    it stands on, where its foot follows the curve below them
    (docs/definitions/frame.md); a boss's round side so too (revision 28,
    step 3), and a tube's bore (its forty-fifth part); a ball's or a dome's
    surface and a cone's side, as standing on a face (its forty-fourth and
    forty-fifth parts: :func:`_stood_surface`), in a tube's bore too, what
    is on it kept within the bore (its forty-seventh part:
    :func:`_into_bore_wall`). It has no other face (a guard).
    """
    far = SOLVE[item.kind].far_face(up)
    for name, face in list(layout.faces.get(key, {}).items()):
        if _stood_surface(face):
            continue
        if name.startswith("inner "):
            continue  # hollowed, its inside as on a flat face (its forty-sixth part)
        if name != far and not _clear_sides(face, up):  # a guard: none other (revision 28, step 3)
            layout.close(key, name, "unable",
                         f"{item.id} stands round a side: only its far face and its flat sides take anything, "
                         "for now")  # fmt: skip

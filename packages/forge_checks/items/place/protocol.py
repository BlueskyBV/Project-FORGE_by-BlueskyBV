"""What the judge's own placement asks of a kind of item: the ``place`` role's protocol (V2-stage4b-0b-inventory.md, 2.2).

Each kind's module overrides what its kind does its own way; the methods
here are what every other kind does. ``place.py`` asks the registry when
placing, never when imported, so these modules use its vocabulary.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

from forge_spec.draft import EdgeRule, EdgeSet, Item, On, Place, Through, UpTo
from forge_spec.schema import KINDS, Category

from forge_checks.outlines import Outline
from forge_checks.place import (
    FLAT_AXES,
    Copy,
    Face,
    FlatFace,
    Hollow,
    Material,
    PlaceError,
    Point,
    RoundSide,
    Solid,
    Vec,
    _footprint,
    _Layout,
    _mm,
    _standing,
    direction_of,
)

Edges = tuple[tuple[str, str], ...]


class PlaceKind:
    """One kind of item, as the judge places it from its definition."""

    #: The kind this entry is for.
    key = ""

    @property
    def hollowable(self) -> bool:
        """Published: a shell may hollow it (its definition says so: shell.md)."""
        return KINDS[self.key].hollowable

    #: A first body or a body on a face runs along the axis it names, or the face's normal (a round or outlined body).
    axial = False
    #: It is joined to what it stands on by its ``-end`` (a round or outlined body, a ball), not the face opposite its up.
    joined_by_end = False
    #: It rounds another's edges (a fillet, a chamfer).
    rounds_edges = False
    #: Its rank in the order the part is made in (frame.md): of what can be made, the lowest first. Roundings and threads
    #: are 1: after everything that doesn't say it is made after one.
    order_rank = 0
    #: Published: the solver keeps its hollow's box (not a ball's).
    cavity_boxed = True
    #: Published: the rims its edge sets name, by the two faces each lies between; ``both_ends``: ``both`` is its top and bottom.
    rims: ClassVar[Mapping[str, Edges]] = {}
    both_ends = False

    #: It may lean from square to its flat face (``tilt``; place.md): a hole, a boss, a post, a block and a cylinder.
    leans = False
    #: The field it rises by out of the face it stands on (a cylinder's, its length).
    rise = "height"
    #: Standing round a side, on a ball or on a cone, its outline lies along the axes a flat face facing its way out
    #: there has, as it stands on such a face, then moved: an extrusion's (revision 28, step 4's thirty-fourth part;
    #: the solver's own). Else round it and along its axis (its meridian).
    flat_outline = False

    def turnable(self, item: Item) -> bool:
        """Whether a ``place.turn`` turns it in its face's plane (place.md): a slot, a rectangular pocket, a rib, a tab, a
        block, a post and a line of letters."""
        return False

    @property
    def made(self) -> bool:
        """It is made, not a change to another (a modifier)."""
        return KINDS[self.key].category is not Category.MODIFY

    @property
    def is_body(self) -> bool:
        """A body: the first sits on the origin, every other stands on a face."""
        return KINDS[self.key].category is Category.BODY

    @property
    def taken(self) -> bool:
        """A cut: taken from the material under the face it is on."""
        return KINDS[self.key].category is Category.CUT

    @property
    def goes_round_side(self) -> bool:
        """It may go round a round side (a standing feature, a hole)."""
        return KINDS[self.key].category is Category.ADD

    #: It may go on a ball's, a dome's or a cone's curved surface (item 3b's second and third steps): a hole, a boss,
    #: a post.
    goes_on_curved = False

    @property
    def goes_on_ball(self) -> bool:
        """Whether it goes on a ball's or a dome's surface: what goes on any curved surface, and a pocket, its floor
        square to the ball's radius at its point (revision 28, step 4's twenty-third part)."""
        return self.goes_on_curved

    @property
    def goes_on_cone(self) -> bool:
        """Whether it goes on a cone's side: what goes on any curved surface, and a pocket, as on a ball (revision 28,
        step 4's twenty-fourth part)."""
        return self.goes_on_ball

    # ------------------------------------------------------------------
    # Its own
    # ------------------------------------------------------------------
    def read(self, item: Item, layout: _Layout) -> None:
        """What placing reads of the item before anything is placed (a shell's body, a hole's diameter)."""

    def footprint(
        self, item: Item, diameters: Mapping[str, float], axes: tuple[str, str]
    ) -> Outline:
        """Its outline on a flat face with these axes, centred on the origin of the face's coordinates."""
        raise PlaceError(item.id, f"a {item.kind} has no footprint on a face")

    def extent(
        self, item: Item, foot: Outline
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """How far it reaches back and forth along a face's two axes from its point: its footprint's box."""
        (c1, c2), (h1, h2) = foot.centre, foot.half
        return (c1 - h1, c1 + h1), (c2 - h2, c2 + h2)

    def covers(
        self, item: Item, diameters: Mapping[str, float], face: FlatFace
    ) -> Outline | None:
        """What it covers on a flat face, centred on the origin of the face's coordinates: its footprint."""
        return _footprint(item, diameters, face.axes)

    def mouth(self, item: Item, layout: _Layout, face: FlatFace, at: Point) -> Outline:
        """The outline a cut goes in through: what it covers (a line of letters' ink's box), or its outline."""
        from forge_checks.place import _covering

        covering = _covering(item, layout.diameters, face)
        if (
            covering is None
        ):  # letters with no ink take nothing: their line's box stands for them
            covering = _footprint(item, layout.diameters, face.axes)
        return covering.moved(*at)

    def embossed(self, item: Item) -> bool:
        """A cut that stands out of the face instead (letters embossed)."""
        return False

    def cut_through(self, item: Item) -> None:
        """A cut through all the material under its mouth: refused where it can't be."""

    def after_cut(self, item: Item, face: FlatFace, index: int, point: Vec, mouth: Outline, depth: float,
                  layout: _Layout) -> None:  # fmt: skip
        """What a cut's copy makes beyond its own span (a pocket's floor)."""

    def round_frame(
        self, item: Item, direction: Vec, axis: str, layout: _Layout
    ) -> tuple[str | None, tuple[str, str] | None, float]:
        """Round a side, facing ``direction`` off its ``axis``: the way it stands, its axes, and how far it reaches along the side."""
        up = direction_of(direction)
        if up is None:
            raise PlaceError(
                item.id,
                "a standing feature stands round a side only where it faces along a frame axis",
            )
        around = next(a for a in "xyz" if a not in (up[1], axis))
        axes = FLAT_AXES[up[1]] if self.flat_outline else (around, axis)
        foot = _footprint(item, layout.diameters, axes)
        reach_along = abs(foot.centre[axes.index(axis)]) + foot.half[axes.index(axis)]  # along it from its point
        return up, axes, reach_along

    def round_copy(self, item: Item, side: RoundSide, host: tuple[str, int, str], index: int, point: Vec,
                   direction: Vec, up: str | None, axes: tuple[str, str] | None, layout: _Layout) -> Copy:  # fmt: skip
        """One copy round a side: standing on it."""
        assert axes is not None and up is not None
        return _standing(item, side, host, index, point, up, axes, layout)

    def round_mouth(self, item: Item, layout: _Layout, axis: str) -> Outline:
        """A flat-floored cut's outline round a side (a keyway's, a pocket's: slot.md, pocket.md, "Round a side"), on
        the plane touching the side along the line through its point: its first axis round the side, its second along
        its axis, ``axis``."""
        raise PlaceError(item.id, f"a {item.kind} has no outline round a side")

    def body(self, item: Item, layout: _Layout, key: tuple[str, int], host: tuple[str, int, str] | None,
             point: Vec, up: str, axes: tuple[str, str], under: tuple[tuple[Outline, ...], Material] | None,
             faces: dict[str, Face]) -> tuple[Vec, Vec]:  # fmt: skip
        """A body's or standing feature's bounds, its faces put in ``faces`` (or closed)."""
        raise PlaceError(item.id, f"a {item.kind} doesn't stand on a face")

    def ends(self, item: Item, layout: _Layout, key: tuple[str, int], point: Vec, up: str, axes: tuple[str, str],
             under: tuple[tuple[Outline, ...], Material] | None, faces: dict[str, Face], section: Outline,
             at: tuple[float, float]) -> tuple[Vec, Vec]:  # fmt: skip
        """An outlined body's two far corners, its flat ends put in ``faces``."""
        raise PlaceError(item.id, f"a {item.kind} has no outline")

    def round_ended(self, item: Item) -> bool:
        """Whether its far end is round, not flat (a tab's half-disc)."""
        return False

    def end_height(self, item: Item, top: bool) -> float | None:
        """How far up its axis its flat ``+end`` is (``-end``: ``top`` False), where others of its faces may face that
        way too (a revolution's shoulders; infinite where it has no flat end there); None where only its end does."""
        return None

    def far(self, up: str) -> str:
        """The face that takes things where it stands round a side: its far one."""
        return up

    def bore_taper(self, item: Item) -> tuple[float, float, float] | None:
        """Where its foot follows its taper (:meth:`taper_foot`) and it has a ring's bore, the bore's, as its outer
        rim's (a revolution's: revision 28, step 4's fortieth part); None where not."""
        return None

    def taper_foot(self, item: Item) -> tuple[float, float, float] | None:
        """Round a side or on a cone's side, its foot follows its taper (a cone's: revision 28, step 4's thirty-seventh
        part): its base's radius, its top's and its length; None where it doesn't."""
        return None

    def rim_on_straight(self, item: Item) -> bool:
        """Whether its foot's rim lies on the plane touching what it stands on at its point (a revolution's whose side
        slopes away from its -end; a cone's foot follows its taper there, a dome's its curve), so that round a side or
        on a cone's side, straight along their axis, it would touch them there."""
        return False

    #: Hollowed standing round a side, on a ball or on a cone, its hollow stays above the plane touching what it stands
    #: on at its point (revision 28, step 4's thirty-sixth part); not a ball's nor a dome's.
    hollow_over_foot = True

    def under_far(self, item: Item, far: FlatFace, extra: float) -> Material:
        """The material under its far face ``far`` standing on a ball or on a cone, along its axis: its own height, and
        ``extra`` more of what it stands on (a ball's or a dome's; none on a cone's side, for now) where its own runs
        right down to its foot (V2-stage4b-0c.md 3.5, revision 28, step 1; a revolution's its outline's own: its
        thirty-fifth part)."""
        return Solid(_mm(item, self.rise) + extra)

    # ------------------------------------------------------------------
    # The order the part is made in (frame.md)
    # ------------------------------------------------------------------
    def acts_on(self, item: Item) -> set[str]:
        """The items it acts on, by id: what it stands on or cuts into, is concentric with, or changes, the item whose
        face it is cut up to, and the one it takes the part as of. All of them are made before it, as the judge has it."""
        found: set[str] = set()
        on, of, place = item.get("on"), item.get("of"), item.get("place")
        if isinstance(on, On):
            found.add(on.item)
        if isinstance(place, Place) and place.concentric:
            found.add(place.concentric)
        if isinstance(of, str):
            found.add(of)
        edges, depth = item.get("edges"), item.get("depth")
        if isinstance(edges, EdgeRule):
            found |= set(edges.names())
        if isinstance(edges, EdgeSet):
            found |= {name for name in (edges.of, edges.where_meets) if name}
        if isinstance(depth, UpTo):
            found.add(depth.face.item)
        once = self.as_of(item)
        return found | {once} if once else found

    def as_of(self, item: Item) -> str:
        """The item once made the part is taken as, for how deep it goes or for the edges its rule comes to (schema 1.19);
        "" for all there is."""
        depth, edges = item.get("depth"), item.get("edges")
        if isinstance(depth, Through):
            return depth.as_of
        return edges.as_of if isinstance(edges, EdgeRule) else ""

    # ------------------------------------------------------------------
    # Published: asked of the item another acts on
    # ------------------------------------------------------------------
    def edges(self, which: str, up: str) -> Edges:
        """Its edges ``which``, each by the two faces it lies between."""
        if which == "both" and self.both_ends:
            return self.rims["top"] + self.rims["bottom"]
        return self.rims.get(which, ())

    def openable(self, item: Item) -> set[str]:
        """The faces a shell may leave open."""
        return set()

    def rim(self, item: Item, face: FlatFace, thickness: float, floor: float, hollow: Hollow,
            rounded: Mapping[frozenset[str], tuple[float, bool]]) -> FlatFace | None:  # fmt: skip
        """The rim a shell leaves of a face it leaves open, ``thickness`` walls round the ``hollow`` and ``floor`` the one
        opposite an open face (shell.md, "The rim"): the face less the hollow's mouth, its material what was under it;
        None where it takes nothing yet. ``rounded``: the body's edges rounded before it was hollowed, by their two
        faces: how much, and whether bevelled."""
        return None

    def hollow(self, item: Item, layout: _Layout, key: tuple[str, int], base: Vec, up: str, lo: Vec, hi: Vec,
               shell: Item, thickness: float, floor: float | None, open_faces: frozenset[str]) -> None:  # fmt: skip
        """Hollow one copy: its walls as the material under its faces, its inside faces, and the hollow."""
        raise PlaceError(
            shell.id,
            f"a shell hollows a block, a cylinder, a cone or a sphere, not a {item.kind}",
        )

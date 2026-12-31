"""What the placement solver asks of a kind of item: the ``solve`` role's protocol (V2-stage4b-0b-inventory.md, 2.3).

Each kind's module answers for its own kind (moved from ``placement.py`` at
stage 4b.0b's step 3); what is here is the default the kinds fall to.
"Published" answers are given by the item another acts on: the hollowed
body, the rounded body.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from forge_registry import reserved

from forge_spec.draft import EdgeRule, EdgeSet, On, Place, Through, UpTo
from forge_spec.schema import KINDS, Category

if TYPE_CHECKING:
    from forge_spec.draft import Item
    from forge_spec.geometry import Face, FlatFace, Part
    from forge_spec.items.solve._common import Hollowing
    from forge_spec.outline import Shape
    from forge_spec.placement import Instance, Layout

Vec = tuple[float, float, float]


class SolveKind:
    """One kind of item, as the solver places it."""

    #: The kind this entry is for.
    key = ""
    #: The fields it rises by from what it stands on, the first given.
    rises_by: tuple[str, ...] = ("height",)
    #: Made from an outline: an extrusion, a revolution.
    profiled = False
    #: Round: it stands on its -end, and rises along its axis.
    round = False
    #: It has an axis to choose (``axis``): a first body's points along it, a standing one's along its face's normal.
    axial = False
    #: Its outline spun about its axis (a revolution): round about its point, the same however it is turned.
    spun = False

    @property
    def hollowable(self) -> bool:
        """Published: a shell may hollow it (its definition says so: shell.md)."""
        return KINDS[self.key].hollowable

    #: Hollow already, by its bore: no shell may hollow it.
    bored = False
    #: It hollows another (a shell).
    hollows = False
    #: It rounds another's edges (a fillet, a chamfer).
    rounding = False
    #: Its rank in the order the part is made in (frame.md): of what can be made, the lowest first. Roundings and threads
    #: are 1: after everything that doesn't say it is made after one.
    order_rank = 0
    #: It cuts a thread into the rod it names (``of``).
    threads = False
    #: Letters: it covers its ink's box, and isn't checked over openings or severing as a cut.
    lettered = False
    #: Its foot on a round side is round (a hole's, a boss's).
    round_foot = False
    #: A shell's inner faces of it are named by its own fields (a block's).
    shell_fields = False
    #: Its material its outline on the face it stands on, straight out of it to its height, a box (a block's, a
    #: post's, a rib's, a tab's): what is inside it turned in its face is found by that outline turned.
    prism = False

    # ------------------------------------------------------------------
    # The order the part is made in (frame.md)
    # ------------------------------------------------------------------
    def acts_on(self, item: Item) -> set[str]:
        """The items it acts on, by id: what it stands on or cuts into, is concentric with, or changes, the item whose
        face it is cut up to, and the one it takes the part as of. All of them are made before it."""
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
    # What it is to the part
    # ------------------------------------------------------------------
    @property
    def body(self) -> bool:
        return KINDS[self.key].category is Category.BODY

    @property
    def cut(self) -> bool:
        return KINDS[self.key].category is Category.CUT

    @property
    def adds(self) -> bool:
        """Whether it stands on what it is placed on (a boss, a post, a tab, a rib)."""
        return KINDS[self.key].category is Category.ADD

    @property
    def modifies(self) -> bool:
        """Whether it places nothing itself (a rounding, a shell, a thread)."""
        return KINDS[self.key].category is Category.MODIFY

    @property
    def solid(self) -> bool:
        """Whether it is material: a body or a standing item."""
        return KINDS[self.key].category in (Category.BODY, Category.ADD)

    @property
    def stands(self) -> bool:
        """Whether it stands where it is placed, with bounds and faces of its own: a body, a standing item, a region."""
        return KINDS[self.key].category in (
            Category.BODY,
            Category.ADD,
            Category.REGION,
        )

    @property
    def on_round_side(self) -> bool:
        """Whether it may go round a round side (a standing item; a hole)."""
        return self.adds

    #: Whether it goes on a ball's, a dome's or a cone's curved surface (item 3b's second and third steps): a hole, a
    #: boss, a post.
    on_curved = False
    #: Standing round a side, on a ball or on a cone, its outline lies along the axes a flat face facing its way out
    #: there has (FACE_AXES), as it stands on such a face, then moved: an extrusion's (V2-stage4b-0c.md 3.5, revision
    #: 28, step 4's thirty-fourth part). Else round it and along its axis (its meridian).
    flat_outline = False

    @property
    def on_ball(self) -> bool:
        """Whether it goes on a ball's or a dome's surface: what goes on any curved surface, and a cut of its own
        outline cut in along the ball's radius, its floor square to it (a pocket: V2-stage4b-0c.md 3.5, revision 28,
        step 4's twenty-third part)."""
        return self.on_curved

    @property
    def on_cone(self) -> bool:
        """Whether it goes on a cone's side: what goes on any curved surface, and a pocket, as on a ball (revision 28,
        step 4's twenty-fourth part)."""
        return self.on_ball

    def sinks(self, item: Item) -> bool:
        """Whether, standing on a flat face, some of it goes into the face (a whole ball, half sunk into it): what is
        cut there before it, where its foot is, it fills."""
        return False

    def holds_point(self, item: Item, copy: Instance, p: Vec, layout: Layout) -> bool:
        """Whether a point lies strictly inside a copy of it, upright (more than ``EPS`` in): its material as its kind
        makes it, unturned (a box's) or as turned (an extrusion's, by its +end's outline); False for a kind that isn't
        material."""
        return False

    def bore_taper(self, item: Item) -> tuple[float, float, float] | None:
        """Where its foot follows its taper (:meth:`taper_foot`) and it has a ring's bore, the bore's, as its outer
        rim's (a revolution's: V2-stage4b-0c.md 3.5, revision 28, step 4's fortieth part); None where not."""
        return None

    def taper_foot(self, item: Item) -> tuple[float, float, float] | None:
        """Round a side or on a cone's side, its foot follows its taper (a cone's: V2-stage4b-0c.md 3.5, revision 28,
        step 4's thirty-seventh part): its base's radius, its top's and its length; None where it doesn't."""
        return None

    def rim_on_straight(self, item: Item) -> bool:
        """Whether its foot's rim lies on the plane touching what it stands on at its point, so that round a side or on
        a cone's side, straight along their axis, it would touch them there, where its foot has no height (a revolution's
        whose side slopes away from its -end: V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-fifth part; a cone's
        foot follows its taper there, a dome's its curve)."""
        return False

    # ------------------------------------------------------------------
    # Its own
    # ------------------------------------------------------------------
    def height(self, item: Item) -> tuple[float, str] | None:
        """How far it rises out of what it stands on, and the field."""
        from forge_spec.items.solve._common import _length_of

        for name in self.rises_by:
            value = _length_of(item, name)
            if value is not None:
                return value, name
        return None

    def outline_fields(
        self, item: Item, axes: tuple[str, str] | None = None, k: int | None = None
    ) -> tuple[str, ...]:
        """The fields its outline on its face comes from; with ``k``, only along that axis."""
        return ()

    def outline(
        self, item: Item, layout: Layout, axes: tuple[str, str]
    ) -> tuple[Part, ...]:
        """Its outline on the face, centred on its position, in the face's axes."""
        return ()

    def far_outline(self, item: Item, layout: Layout, axes: tuple[str, str]) -> tuple[Part, ...]:
        """A cut's outline where its way in crosses another face, coming out there (a hole right through): its
        outline."""
        return self.outline(item, layout, axes)

    def foot_outline(self, item: Item) -> tuple[Part, ...]:
        """What it covers standing round a side, on a ball or on a cone where it has no outline on its face: the box
        round its own foot, about its point (an extrusion's outline's: V2-stage4b-0c.md 3.5, revision 28, step 4's
        thirty-fourth part); nothing where it has none."""
        from forge_spec.geometry import rect

        shape = self.footing(item)
        if shape is None:
            return ()
        (l1, l2), (h1, h2) = shape.box()
        return (rect(max(-l1, h1), max(-l2, h2)),)

    def covers(self, item: Item, layout: Layout, face: FlatFace) -> tuple[Part, ...]:
        """What it covers on a flat face, for its fit and what it meets: its outline."""
        return self.outline(item, layout, face.axes)

    def reaches(
        self, item: Item
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """How far a profiled body reaches back and forth along a face's two axes from the point it stands at."""
        return None

    def footing(self, item: Item) -> Shape | None:
        """What of a profiled body meets the face it stands on."""
        return None

    def bore_reach(self, item: Item) -> float:
        """How far its bore reaches round its axis at its foot (a tube's: its inner radius), where nothing of it meets
        the face it stands on; 0 for none."""
        return 0.0

    def rises_square(self, item: Item) -> bool:
        """Whether its side rises square from its foot's rim (a rod's, a box's), lying along a wall it is as wide as;
        not a ball's or a cone's, leaving it there."""
        return True

    #: The fields that make it wider above its foot (:meth:`widest`).
    widens_by: tuple[str, ...] = ()

    def widest(self, item: Item, layout: Layout, axes: tuple[str, str], height: float) -> tuple[Part, ...] | None:
        """What it covers on a flat face as wide as it is within ``height`` of its foot along its axis, where that is
        wider than its foot (a cone wider at its top, a revolution wider above its -end): what stands on a pocket's
        floor lies within its walls as high as they rise (frame.md); None where it is no wider there."""
        return None

    def turnable(
        self, item: Item, layout: Layout, axes: tuple[str, str]
    ) -> tuple[float, float, float] | None:
        """Its outline on a flat face as a rounded rectangle about its point, before any turn: its half sizes along the
        face's two axes and its corners' radius; None for a kind ``place.turn`` doesn't turn (1b's first move)."""
        return None

    def turned_shape(self, item: Item, layout: Layout, axes: tuple[str, str]) -> Shape | None:
        """Its outline on a flat face about its point, where a turn turns it as that outline and, unturned, it is
        placed by its reach (an extrusion's: V2-stage4b-0c.md 3.5, revision 26, item 7): turned, it is placed, held
        apart and its far face's material held by that outline turned (:func:`~forge_spec.placement.turned_outline`),
        as a turned box is by its rectangle; None for any other kind."""
        return None

    def shape(self, item: Item, layout: Layout, axes: tuple[str, str]) -> Shape | None:
        """Its outline on a flat face about its point, before any turn, where it is an outline of lines that parts
        can't make (a hexagonal pocket's); None where its outline is its parts. Placed, held apart and its depth
        held as a turned item's is, by this outline (turned too where it is: :func:`~forge_spec.placement.
        turned_outline`); its :meth:`outline`, the box round it."""
        return None

    def check_shape(self, item: Item, at: str, layout: Layout) -> None:
        """What can't be true of its own sizes, wherever it is placed."""

    def resolve_diameter(self, item: Item, at: str, layout: Layout) -> None:
        """Its diameter, as the layout holds it, where it is given as a fit (a hole's)."""

    def first_up(self, item: Item, layout: Layout, at: str) -> str:
        """The way the first body rises from the origin: along its axis, assumed z (upright) where the brief doesn't say."""
        if not self.axial:
            return "+z"
        from forge_spec.items.solve._common import _choice_of

        axis = _choice_of(item, "axis")
        if axis is None:
            layout.assume(
                at, f"{item.id}: its axis is z (upright); the brief doesn't say"
            )
            axis = "z"
        return "+" + axis

    def stand(self, item: Item, base: Vec, up: str, axes: tuple[str, str], key: tuple[str, int], layout: Layout,
              host: str | None, joined: str) -> tuple[Vec, Vec, str, dict[str, str]]:  # fmt: skip
        """Its bounds and faces standing at ``base``, rising along ``up``: its bounds, its far face, and the field each axis is."""
        layout.faces[key] = {}
        return base, base, "", {}

    def far_face(self, up: str) -> str:
        """Its far face, standing round a side: the only one that takes anything there, for now."""
        return up

    #: Hollowed standing round a side, on a ball or on a cone, its hollow stays above the plane touching what it stands
    #: on at its point (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-sixth part); not a ball's, centred on it,
    #: nor a dome's, from its flat face.
    hollow_over_foot = True

    def under_far(self, item: Item, extra: float) -> float:
        """The least material under its far face standing on a ball or on a cone, along its axis: its own height, and
        ``extra`` more of what it stands on (a ball's or a dome's; none on a cone's side, for now) where its own runs
        right down to its foot (V2-stage4b-0c.md 3.5, revision 28, step 1; a revolution's its outline's own: its
        thirty-fifth part)."""
        from forge_spec.items.solve._common import _size

        return _size(item, self.rises_by[0]) + extra

    def floor(self, item: Item, copy: Instance, face: FlatFace, material: float, key: tuple[str, int],
              layout: Layout) -> None:  # fmt: skip
        """A floor others can go into (a pocket's)."""

    def embossed(self, item: Item) -> bool:
        """Whether it stands out of its face (raised letters), not into it."""
        return False

    # ------------------------------------------------------------------
    # Published: asked of the item another acts on
    # ------------------------------------------------------------------
    def open_faces_allowed(self, item: Item) -> set[str]:
        """The faces a shell may leave open."""
        return set()

    def floor_fault(
        self,
        item: Item,
        outer: set[str],
        open_faces: set[str],
        floored: list[str],
        shell: Item,
    ) -> str | None:
        """Why a shell of it can't have the floor it gives, if it can't."""
        return None

    def hollow(self, item: Item, key: tuple[str, int], lo: Vec, hi: Vec, up: str, layout: Layout,
               fields: dict[str, str], h: Hollowing) -> None:  # fmt: skip
        """Its hollow: its walls as the material, its cavity and its inner faces."""

    def rim(self, item: Item, face: FlatFace, h: Hollowing, cavity: tuple[Vec, Vec] | None,
            rounded: Mapping[frozenset[str], tuple[float, bool]]) -> FlatFace | None:  # fmt: skip
        """The rim a shell leaves of a face it leaves open (shell.md, "The rim"): the face less the hollow's mouth, its
        material what was under it; None where it takes nothing yet. ``cavity``: the box round the hollow, where the
        kind keeps one; ``rounded``: the body's own edges rounded (or bevelled) before it, each with its size and
        whether it is a bevel, which the hollow follows."""
        return None

    def edges(self, which: str, up: str) -> list[tuple[str, str]]:
        """Each edge of its edge set ``which``, as the two faces it lies between (docs/definitions/edges.md)."""
        return []

    def edges_named(self, item: Item, which: str, up: str, faces: Mapping[str, Face]) -> list[tuple[str, str]]:
        """:meth:`edges`, of this item, its copy's faces ``faces`` (none: any of them): a round-ended tab's differ."""
        return self.edges(which, up)

    # Reserved (V2-stage4b-0b.md, 3 and 4): named and owned now, filled by the step named, never added then.

    @reserved("4b.0d2")
    def face_roles(self, item: Item) -> tuple[str, ...]:
        """Its faces' roles (item 12): how they split under cuts and merge across tangent joins, a copy's by its pattern coordinates."""
        raise NotImplementedError

    @reserved("4b.0d2")
    def edge_roles(self, item: Item) -> tuple[tuple[str, str], ...]:
        """Its edges' roles, each the two face roles that meet there (item 12)."""
        raise NotImplementedError

    @reserved("4b.0d2")
    def select(self, item: Item, rule: Any) -> Any:
        """A selection rule's faces or edges of it (item 12), resolved before confirmation and stored as explicit face or edge definitions (role pairs and sample points)."""
        raise NotImplementedError

    @reserved("4b.0d4")
    def expand(self, item: Item) -> tuple[Item, ...]:
        """A composite's ordinary items, expanded before confirmation and shown expanded (item 20)."""
        raise NotImplementedError

    @reserved("4b.0d4")
    def tables_read(self, item: Item) -> tuple[str, ...]:
        """The standard and material tables, files and editions it reads, locked in the confirmed spec's hash (item 27)."""
        raise NotImplementedError

    @reserved("4b.0d4")
    def proposals(self, item: Item) -> dict[str, Any]:
        """What it resolves before confirmation, stored as explicit geometry or values and shown (item 28)."""
        raise NotImplementedError

    @reserved("stage 8")
    def interfaces(self, item: Item) -> tuple[Any, ...]:
        """The interfaces it publishes in the spec for mates and actuators (item 16): section 4's slot, judged by stage 8's checks in ``forge_checks``."""
        raise NotImplementedError

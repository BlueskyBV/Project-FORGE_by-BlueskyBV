"""What the planner asks of a kind of item: the ``plan`` role's protocol (V2-stage4b-0b-inventory.md, 2.1).

Each kind's module answers for its own kind (moved from ``planner.py``,
``tools.py``, ``edges.py``, ``shells.py``, ``threads.py`` and ``regions.py``
at stage 4b.0b's step 3); what is here is the default the kinds fall to.
A body's, a cut's and a standing feature's ways of being made into tools
are their families' (``_families.py``). "Published" answers are given by
the item another acts on: the rounded, hollowed, threaded or hosting item.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from forge_registry import reserved
from forge_spec.draft import EdgeRule, EdgeSet, On, Place, Through, UpTo
from forge_spec.schema import KINDS, Category

from forge_plan.errors import PlanError

if TYPE_CHECKING:
    from forge_spec.draft import Item
    from forge_spec.geometry import Face, FlatFace, Part
    from forge_spec.outline import Shape
    from forge_spec.placement import Instance

    from forge_plan.items.plan._edges import Queries
    from forge_plan.tools import Context
    from forge_plan.write import Box, Chain

Vec = tuple[float, float, float]


class PlanKind:
    """One kind of item, as the planner writes it."""

    #: The kind this entry is for.
    key = ""
    #: Its copies are made into tools, joined to or taken from the part (a body's, a cut's, a standing feature's).
    made_into_tools = False
    #: Its tools are taken from the part, not joined to it (a cut's).
    taken = False
    #: It rounds another's edges; ``bevel``: by a chamfer, not a fillet.
    rounding = False
    bevel = False
    #: It hollows another (a shell); it is letters (a text); it threads a rod (a thread).
    hollows = False
    lettered = False
    threads = False
    #: Published: a thread may go on it, ``rod_length`` its threaded length's field.
    threadable = False
    rod_length = "length"
    #: Published: its bore runs its whole length, and past its ends there is nothing (a tube's).
    bored = False
    #: Published: a cut whose rims a rounding names (a hole's, a slot's, a pocket's); one with a floor (a pocket's).
    rimmed_cut = False
    floored = False
    #: The name its floor takes: a pocket's ``bottom``; a slot's, a hole's ``floor``.
    floor_name = "floor"
    #: Published: a box whose bottom edges a rounding may name, and all twelve (a block's).
    bottom_edges = False
    #: It goes into a round side (a hole).
    goes_round_side = False
    #: Its section is round about its axis (a boss's): on a ball's surface or a cone's side, turned an eighth about it,
    #: its seam off theirs (a box's, a rib's or a tab's, straight or round-ended, isn't).
    round_section = False
    #: It is cut into a round side square to the plane touching it, its floor flat (a slot, a keyway, along its axis; a
    #: pocket: slot.md, pocket.md, "Round a side").
    flat_round = False
    #: The faces of it round its axis that take things, OpenCascade's seam on each where its frame's first axis points (a
    #: rod's and a boss's side; a tube's side and bore): its last construction makes it with that seam cleared of
    #: what is on them (V2-stage4.md, 5.8).
    seam_faces: tuple[str, ...] = ()

    @property
    def planned(self) -> bool:
        """Whether the planner writes it at all (a region is designed later, by stage 5)."""
        return KINDS[self.key].category is not Category.REGION

    # ------------------------------------------------------------------
    # Its own
    # ------------------------------------------------------------------
    def tool(
        self, chain: Chain, ctx: Context, item: Item, copy: Instance, how: str
    ) -> list[str]:
        """One copy's tool pieces, made ``how``."""
        raise PlanError(f"a {item.kind} isn't compiled", item=item.id)

    def round_mouth(self, ctx: Context, item: Item, copy: Instance) -> tuple[float, tuple[float, float], float] | None:
        """A round cut's mouth: its radius, the way its wall goes in from it (away from its axis, up it), and how far;
        None for any other (:mod:`forge_plan.rims`)."""
        return None

    def sharp_mouth(self, ctx: Context, item: Item, copy: Instance) -> tuple[Shape, float] | None:
        """A cut's mouth whose corners are sharp, on a flat face: its outline there about its point, in the face's
        axes, turned as it is, and how deep its walls go; None for any other (:mod:`forge_plan.rims`)."""
        return None

    def bevel_section(self, ctx: Context, item: Item, copy: Instance, size: float, joint: bool,
                      hollowed: bool = False, clear: bool = True) -> list[list[tuple[float, float]]] | None:  # fmt: skip
        """A bevel of its rim round its axis (``joint``: of its joint with the flat face it stands on) as the sections
        the definitions give it, to be turned about the line along ``copy.normal`` through ``copy.origin`` (5.9): each
        an outline (distance from the axis, height along it) to join to the part (a joint) or take from it (a rim); None
        where it isn't made so. ``hollowed``: made after its hollow (frame.md, "The order"); ``clear``: only where
        nothing on it comes within the bevel's band, which the ring would run into."""
        return None

    def rim_sections(self, ctx: Context, item: Item, copy: Instance, which: str, size: float,
                     bevel: bool, clear: bool = True) -> list[list[list[float]]] | None:  # fmt: skip
        """A rounding (``bevel``: a bevel) of its edges ``which`` as the sections the definitions give it, to be turned
        about the line along ``copy.normal`` through ``copy.origin`` and taken from the part (5.12): each an outline's
        points (distance from the axis, height along it, and an arc's middle), carried out into the air beyond; None
        where OpenCascade's own is what the definitions say, or the ring would run into something else (asked only
        where ``clear``)."""
        return None

    def other_construction(
        self, ctx: Context, item: Item
    ) -> tuple[str, str, Any] | None:
        """Its construction proven equal to its definition's, if any: (how, proof, whether it applies)."""
        return None

    def into_round_side(self, ctx: Context, item: Item) -> bool:
        """Whether it goes into a round side from outside, its definition's tool touching the side along a line (5.2)."""
        return False

    def turned_by(self, ctx: Context, item: Item) -> tuple[float, float]:
        """How far its last construction turns each cylinder and cone it makes about its own axis (V2-stage4.md, 5.7),
        as the turn's cosine and sine: a quarter turn."""
        return 0.0, 1.0

    def round_halves(self, item: Item, axis: str) -> tuple[float, float]:
        """A flat-floored cut's half sizes round a side (:attr:`flat_round`) whose axis is ``axis``: round it, and along
        its axis."""
        raise PlanError(f"a {item.kind} isn't cut round a side square to the plane touching it", item=item.id)

    def body_tool(
        self, chain: Chain, ctx: Context, item: Item, copy: Instance, dome_cut: bool
    ) -> str:
        """One copy of a body."""
        raise PlanError(f"a {item.kind} body isn't compiled", item=item.id)

    def cut_tool(self, chain: Chain, ctx: Context, item: Item, copy: Instance, face: Face,
                 mouth: float, far: float) -> list[str]:  # fmt: skip
        """One copy of a cut: its tool's pieces."""
        raise PlanError(f"a {item.kind} cut isn't compiled", item=item.id)

    def outline_of(
        self, item: Item, face: FlatFace
    ) -> tuple[tuple[float, float], tuple[Part, ...]]:
        """A cut's half sizes along the face's axes, and its outline's parts."""
        raise PlanError(f"a {item.kind} has no outline on a face", item=item.id)

    def air_outline(
        self, ctx: Context, item: Item, face: FlatFace
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[Part, ...]]:
        """A cut's half sizes past its mouth and past its far side, and the outline its depth is measured by (5.2)."""
        halves, parts = self.outline_of(item, face)
        return halves, halves, parts

    def section(
        self, item: Item, axes: tuple[str, str]
    ) -> tuple[dict[str, float], float]:
        """A box-like standing item's half sizes across its direction, by frame axis, and its height."""
        raise PlanError(f"a {item.kind} has no box section", item=item.id)

    def standing_tool(
        self, chain: Chain, item: Item, copy: Instance, behind: float
    ) -> str:
        """One copy of a standing feature on a flat face, sunk ``behind`` into what it stands on."""
        from forge_plan.items.plan._tools import _axes, _box_tool, _span_box, _up
        from forge_plan.write import Box

        k, w, u = copy.index, copy.origin, copy.normal
        halves, height = self.section(item, _axes(copy))
        lo, hi = _span_box(w, u, -behind, height, halves)
        tool = _box_tool(chain, item, k, lo, hi, _up(u))
        chain.add_box(Box(*_span_box(w, u, 0.0, height, halves), item.id, k))
        return tool

    def turned_tool(self, chain: Chain, item: Item, copy: Instance, axes: tuple[str, str], shape: Shape, height: float,
                    behind: float) -> str:  # fmt: skip
        """One copy of a standing feature turned in its flat face's plane (1b's first move): its turned outline
        pushed out to its height, sunk ``behind`` into what it stands on."""
        from forge_plan.items.plan._tools import turned_prism

        return turned_prism(chain, item, copy, axes, shape, height, behind)

    def sinkable(self, item: Item) -> bool:
        """Whether its tool may be sunk into what it stands on (5.3)."""
        return True

    def sink_footprint(
        self, item: Item, face: FlatFace, copy: Instance
    ) -> tuple[tuple[Part, ...], dict[str, float]]:
        """Its foot's outline on the face, and its half sizes along the face's axes: its section's."""
        from forge_spec.geometry import rect

        from forge_plan.items.plan._tools import _axes

        halves, _ = self.section(item, _axes(copy))
        return (rect(halves[face.axes[0]], halves[face.axes[1]]),), halves

    def clears(self, ctx: Context, item: Item) -> bool:
        """Whether its last construction makes it with its seam cleared (V2-stage4.md, 5.8): a copy's seam, where
        OpenCascade puts it, comes near what is on it (:meth:`seam_turn`)."""
        return any(self.seam_turn(ctx, item, copy) is not None for copy in ctx.layout.instances.get(item.id, []))

    def unturns(self, ctx: Context, item: Item) -> bool:
        """Whether its last construction makes it as OpenCascade makes it where its definition turns its seam and
        poles clear of what is on it (a ball's or a dome's: V2-stage4.md, 5.8)."""
        return False

    #: Whether it may be made with its poles anywhere (V2-stage4.md, 5.8): a ball, a dome.
    any_pole = False

    def poles_on(self, ctx: Context, item: Item) -> dict[tuple[str, int], Vec]:
        """Where its last construction makes a copy of it, a ball or a dome, with its poles on the one round thing on its
        surface (V2-stage4.md, 5.8): the way from its centre to it, as the copy's tool is made, by the copy; none for
        another kind."""
        return {}

    def seam_turn(self, ctx: Context, item: Item, copy: Instance) -> Any:
        """The turn about its axis a copy of it is made with, its seam cleared of what is on its faces round it
        (:attr:`seam_faces`; ``forge_plan.seams.cone_motion``); an eighth round where nothing there comes near it (what
        another item's plane or edge meets it by may: a slot's wall through a dome's own seam); or None: for a kind with
        none, or one moved with what it stands on, or leaning, or standing on a curved face: its foot, following that, is
        not the same turned (a boss on a rod's side, turned an eighth round with its foot: 4.6 cubic mm wrong)."""
        if not self.seam_faces or copy.frame is not None or copy.direction is not None:
            return None
        from forge_spec.geometry import FlatFace

        if copy.host is not None and not isinstance(ctx.face(copy), FlatFace):
            return None
        from forge_plan.seams import cone_motion, eighth_turn

        found = cone_motion(ctx, item.id, copy.index, copy.origin, copy.normal, self.seam_radius(item),
                            self.seam_faces)  # fmt: skip
        return found if found is not None else eighth_turn(copy.origin, copy.normal)

    def seam_radius(self, item: Item) -> float:
        """The least radius of its faces round its axis (:attr:`seam_faces`), which an angle round them is measured
        on."""
        return self.foot_radius(item)

    def foot_radius(self, item: Item, depth: float = 0.0) -> float:
        """A round section's (:attr:`round_section`) foot's radius: how far it reaches from its axis where it stands
        round a side, on a ball or on a cone, ``depth`` behind its point (a boss's, a cylinder's: its diameter's half;
        a cone's on a cone, widening down its taper)."""
        from forge_plan.items.plan._tools import _mm

        return _mm(item, "diameter") / 2

    def taper_reach(self, item: Item, radius: float) -> float | None:
        """How far behind its point what stands round a side or on a cone's side ``radius`` across its curve there is
        carried where its foot follows its taper (a cone's: V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-seventh
        part), or None (as far as the side asks)."""
        return None

    def side_prism(self, chain: Chain, item: Item, copy: Instance, reach: float) -> tuple[str, Vec, Vec]:
        """Round a side or on a cone's side: as on a ball (:meth:`round_side_prism`), but where its foot follows its
        taper there (a cone's: V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-seventh part)."""
        return self.round_side_prism(chain, item, copy, reach)

    def round_side_prism(
        self, chain: Chain, item: Item, copy: Instance, reach: float
    ) -> tuple[str, Vec, Vec]:
        """A standing feature round a side: its section's prism from ``reach`` behind its point out to its height, and its box."""
        from forge_plan.items.plan._tools import _axes, _box_tool, _span_box, _up

        k, w, u = copy.index, copy.origin, copy.normal
        halves, h = self.section(item, _axes(copy))
        lo, hi = _span_box(w, u, -reach, h, halves)
        # Its vertical edges rounded first where a rounding of them is made early (5.5; revision 28, step 4's
        # thirty-first part), from as deep as it is carried.
        return _box_tool(chain, item, k, lo, hi, _up(u)), lo, hi

    def widest(self, ctx: Context, item: Item) -> tuple[float, float]:
        """A hole's radius and its widest radius."""
        raise PlanError(f"a {item.kind} isn't a hole", item=item.id)

    # ------------------------------------------------------------------
    # Published: asked of the item another acts on
    # ------------------------------------------------------------------
    def box_like(self, item: Item) -> bool:
        """Whether the item is a box: a block, a post, a rib or a straight-ended tab."""
        return False

    #: Its edges along it are its outline's corners, which its tool takes rounded (an extrusion's: 5.5).
    outline_corners = False

    def round_corners(self, item: Item) -> bool:
        """Whether an arc of its outline runs into one of its corners: OpenCascade's bevel there isn't the definition's
        (its legs not as long along the arc), and its round is a spline's near a cylinder."""
        return False

    def corner_boxes(self, item: Item, copy: Instance, which: str, size: float,
                     bevel: bool) -> list[tuple[Box, Box]] | None:  # fmt: skip
        """For each corner of its outline, the box of the region a rounding of the edge along it there takes, and the
        edge's own box, shrunk at its ends (5.5); None where they aren't told apart from its own box."""
        return None

    def own_edges(self, chain: Chain, queries: Queries, target: Item, copy: Instance, which: str,
                  open_faces: set[str], part: str | None) -> frozenset[frozenset[str]]:  # fmt: skip
        """A rounded item's own edges ``which`` (not a joint), as queries; a box's are the planner's own."""
        raise PlanError(f"a {target.kind}'s edges aren't compiled", item=target.id)

    def rim_radius(self, target: Item, end: str, side: str) -> float:
        """A round item's rim's radius at ``end``, round ``side``: a bore's, else its own."""
        from forge_plan.items.plan._edges import _mm

        if side == "bore":
            return _mm(target, "inner_diameter") / 2
        return self.outer_rim(target, end)

    def outer_rim(self, target: Item, end: str) -> float:
        from forge_plan.items.plan._edges import _mm

        return _mm(target, "diameter") / 2

    def pieces(self, cut: Item) -> int:
        """How many lines and arcs a cut's outline is made of (each may be split once more where a seam crosses it)."""
        corner = cut.get("corner_radius")
        return 8 if corner is not None else 4

    def hollow_tool(
        self,
        chain: Chain,
        shell: Item,
        body: Item,
        copy: Instance,
        cavity: tuple[Vec, Vec] | None,
    ) -> str:
        """One copy's hollow: a tool to take from the part, its inside faces named on the body."""
        raise PlanError(f"a {body.kind} can't be hollowed", item=shell.id)

    def acts_on(self, item: Item) -> set[str]:
        """The items it acts on, by id: those it can't be made without (what it stands on or cuts into, is concentric with,
        or changes, the item whose face it is cut up to, the one it takes the part as of)."""
        found: set[str] = set()
        on, of, place = item.get("on"), item.get("of"), item.get("place")
        if isinstance(on, On):
            found.add(on.item)
        if isinstance(of, str):
            found.add(of)
        if isinstance(place, Place) and place.concentric:
            found.add(place.concentric)
        edges, depth = item.get("edges"), item.get("depth")
        if isinstance(edges, EdgeSet):
            found |= {name for name in (edges.of, edges.where_meets) if name}
        if isinstance(edges, EdgeRule):
            found |= {name for name in (*edges.names(), edges.as_of) if name}
        if isinstance(depth, UpTo):
            found.add(depth.face.item)
        if isinstance(depth, Through) and depth.as_of:
            found.add(depth.as_of)
        return found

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
        """A selection rule's faces or edges of it (item 12), as the ForgeIR queries the compiler turns it into."""
        raise NotImplementedError

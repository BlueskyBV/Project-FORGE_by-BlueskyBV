"""What the generator's draw asks of a kind of feature: the ``draw`` role's protocol (V2-stage4b-0b-inventory.md, 2.4).

At stage 4b.0b's step 2 each method is a thin wrapper of ``generator.py``'s
function that holds the kind's branch today; step 3 moves each kind's
branch into its module, where it overrides the method. Every seed draws as
before: the draw's weighted lists are rebuilt from the kinds' own weights
in today's order (V2-stage4b-0b.md, 3).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator
from typing import Any

from forge_eval.generator import (
    GAP,
    OPPOSITE,
    REACH,
    Array,
    DoesNotFitError,
    Feature,
    Plan,
    _curved_depths_hold,
    _exit_over,
    _first,
    _Flat,
    _flat_axes,
    _Foot,
    _footprint,
    _named,
    _on_ball,
    _on_bore,
    _on_cone,
    _on_exit,
    _on_flat,
    _on_round,
    _on_round_floor,
    _overhanging,
    _Part,
    _pressed_sides,
    _q,
    _register_box,
    _Round,
    _round_cut,
    _sunk,
    _t,
    _through_its_face,
    _touches_falling_edges,
    _turned_ends,
    _turned_sides,
    outline_of,
)
from forge_eval.truth import Copy, Outline2, Prism, Pushed, Step, Turned, Vec


class DrawKind:
    """One kind of feature, as the generator draws and builds it."""

    #: The kind this entry is for.
    key = ""

    #: A hole, a pocket or a slot: a solid taken from the face it is on, to a depth or through (not letters,
    #: whose category is a cut's too).
    cut_out = False

    #: What a standing item's height is, standing on a flat face: its ``length`` (a rod's, a tab's), or its ``height``.
    stand_height = "length"
    #: A boss's round side may touch a face's edge (tangent to it), and fall with it.
    falls_flush = False
    #: Its far end is a disc (a rod's), not a box's face.
    round_far_end = False
    #: Drawn as a pin through a plate (schema 1.14; generator._onto_pin): a cylinder, a boss, a post.
    pins = False
    #: Drawn now and then with its mouth out of its flat face (schema 1.16; generator._started_now_and_then): a hole.
    starts_out = False
    #: Its foot is round, its diameter across (a boss's), standing round a side.
    round_foot = False
    #: It goes on a ball's, a dome's or a cone's curved surface (item 3b's second and third steps): a hole, a boss, a
    #: post; drawn there as many times in a draw as its weight says, in its rank's order.
    on_curved = False
    curved_weight = 0
    curved_rank = 0
    #: It is cut into a ball's or a dome's surface or a cone's side, its outline on the plane touching it at its point
    #: and its floor flat (a pocket's: revision 28, step 4's twenty-third and twenty-fourth parts; a slot's, its
    #: twenty-seventh); ``curved_floor``, that floor takes things (a pocket's: its twenty-sixth).
    outlined_on_curved = False
    curved_floor = False
    #: It may stand flush with a face's edge (one box or boss).
    stands_flush = False
    #: Published: a thread may go on it, ``rod_length`` the size its length is.
    threadable = False
    rod_length = "length"
    #: Published: the faces a shell may leave open (shell.md), in this order; none where no shell hollows it.
    openable: tuple[str, ...] = ()
    #: How often it is hollowed as the first body, where it may be (its edges not rounded): the generator's own rate
    #: when None.
    shelled: float | None = None
    #: It rounds another's edges (a fillet, a chamfer); ``bevels``, by a chamfer's flat; ``rounding_size``, the size
    #: that says how much.
    rounds_edges = False
    bevels = False
    rounding_size = "radius"
    #: It hollows another (a shell).
    hollows = False
    #: Its rank in the order the part is made in (frame.md): of what can be made, the lowest first (a rounding and a thread,
    #: 1, after what doesn't say it is made after one).
    order_rank = 0
    #: What it makes follows the roundings already made (a rounding's, a shell's), not kept clear of them.
    follows_roundings = False
    #: Published: a rounding rounds its rim, on a flat face (a hole's, a pocket's): never recessed, nor round a side.
    round_rim = False
    #: A face of its first copy may take standing items the generator draws (a body's); ``first_hosts_standing``, as
    #: the first body only (a cone: standing on a face, its top takes only what is cut).
    hosts_standing = False
    first_hosts_standing = False
    #: Standing on a face, sunk into it as far as it stands out of it (a whole ball, centred on its point): what is
    #: sunk fills what a cut made before took there, and is counted against that cut's way.
    sinks_into_its_face = False
    #: Drawn now and then flush with a face's edge (a post, a block), over its edge (a block), or touching it (a boss).
    drawn_flush = False
    drawn_overhung = False
    drawn_tangent = False
    #: A cut :func:`~forge_eval.generator.impossible` may make not fit (a hole, a pocket).
    misfits = False
    #: How often :func:`~forge_eval.generator._feature` draws it on a flat face, and where in its list (today's order).
    flat_weight = 0
    flat_rank = 0
    #: How often :func:`~forge_eval.generator._standing_new` draws it, and where in its list (today's order).
    new_weight = 0
    new_rank = 0
    #: Sizes it may have as 0 (a cone's top).
    may_be_zero: frozenset[str] = frozenset()
    #: It turns in its flat face's plane (place.turn): a slot, a pocket (a round one turns into itself), a rib, a tab,
    #: a block, a post, a line of letters; ``turns_all_round``: all the way round (letters read otherwise upside
    #: down), else half a turn (each other outline is the same turned half a turn).
    turnable = False
    turns_all_round = False
    #: Turned, its own outline turned about its point is what it covers and how far it reaches (an extrusion's: its
    #: footprint, its extent and its foot are of that outline turned), not the box round its footprint turned.
    turns_its_outline = False
    #: It leans from square to its flat face (tilt): a hole, a boss, a post, a block, a cylinder.
    leans = False
    #: Leaning, its cross-section is round (a boss's, a cylinder's); and the schema version it leans in (a body's, 1.5).
    leans_round = False
    leans_since: tuple[int, int] = (1, 3)
    #: A cut the generator puts on a turned item's far face, turned with it (place.md, "A turned item's far face"): a
    #: hole, a slot, a pocket. What stands there stands as a box or a rod does, or is spun about its axis.
    cuts_turned_faces = False
    #: Its outline spun about its axis (a revolution): round about its point, the same turned, so it stands on a turned
    #: item's far face too, its far end turned with it (V2-stage4b-0c.md 3.5, revision 26, item 7).
    spun = False

    # ------------------------------------------------------------------
    # Its own
    # ------------------------------------------------------------------
    def footprint(
        self, f: Feature, axes: tuple[str, str]
    ) -> tuple[tuple[float, float], float]:
        """An item's outline on a face with these axes, about its centre: half sizes and corner radius (frame.md, place.md)."""
        s = f.sizes
        # a block or a post: its length along the face's first axis
        return (s["length"] / 2, s["width"] / 2), 0.0

    def corners(self, f: Feature, axes: tuple[str, str]) -> list[tuple[float, float]] | None:
        """An outline of straight sides its footprint is the box round (a hexagonal pocket's): its corners in turn,
        anticlockwise, about its centre along the face's axes, before any turn; None where its footprint is its
        outline. What fits, and keeps clear, by its box; its solid, its side and its rims, by these."""
        return None

    def own_outline(self, f: Feature, axes: tuple[str, str]) -> Outline2 | None:
        """An outline of its own its footprint is the box round (a hexagonal pocket's, a pocket's drawn outline): about
        its point along the face's axes, before any turn; None where its footprint is its outline."""
        corners = self.corners(f, axes)
        if corners is None:
            return None
        return Outline2(corners[0], tuple((c, None, False) for c in (*corners[1:], corners[0])))

    def extent(
        self, f: Feature, axes: tuple[str, str]
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """How far an item reaches back and forth along a face's two axes from the point it is placed by (place.md): an extrusion's outline, from its point (0, 0); anything else, its footprint about its centre."""
        (h1, h2), _ = _footprint(f, axes)
        return (-h1, h1), (-h2, h2)

    def foot_of(self, f: Feature, face: _Flat, at: tuple[float, float]) -> _Foot:
        """What a copy centred at ``at`` covers on a flat face: its outline; letters, their ink's box (it reaches past the line's); a cone wider at its top than its base, its top's circle."""
        half, corner = _footprint(f, face.axes)
        return _Foot(at, half, corner)

    def first(self, f: Feature, part: _Part) -> None:
        raise DoesNotFitError(
            f"a first body is a block, a cylinder, a tube, an extrusion or a revolution here, not a {f.kind}"
        )

    def on_flat(
        self, f: Feature, face: Any, index: int, part: Any, strict: bool
    ) -> list[Any]:
        """Its copies on one copy of a flat face (``generator._on_flat``)."""
        from forge_eval import generator

        return generator._on_flat(f, face, index, part, strict)

    def overhang(
        self, f: Feature, face: _Flat, feet: list[_Foot], strict: bool
    ) -> frozenset[tuple[int, float]]:
        """The sides of a rectangle a single block standing on it reaches past, each its axis's index and which end (frame.md: a body may overhang the face it stands on, but must meet it).

        It reaches past by ``_OVERHANG[0]`` at least, and stays over the face by
        ``_OVERHANG[1]``; the face is a plain rectangle (no corner or side a
        rounding has taken: what is under the overhang there would be air), out
        of any hollow.
        """
        return frozenset()

    def flush(self, f: Feature, face: Any) -> frozenset[tuple[int, float]]:
        """The sides of a face it is flush with (``generator._flush``)."""
        from forge_eval import generator

        return generator._flush(f, face)

    def rise(self, f: Feature) -> float:
        """How far a standing item rises out of the face it stands on: its height, its length, a ball's radius, a revolution's greatest height, embossed letters' depth."""
        s = f.sizes
        return s["height"]

    #: Its side is a round side, standing round a side, on a ball or on a cone with its foot round (``round_foot``):
    #: a boss's, a cylinder's, a tube's (a cone's is a cone's).
    side_is_round = True
    #: Standing round a side, on a ball or on a cone, its outline drawn along the axes a flat face facing its way out
    #: there has, as on such a face, then moved (an extrusion's: revision 28, step 4's thirty-fourth part; the solver's
    #: own ``flat_outline``); its truth :meth:`curved_truth`, its halves :meth:`halves_along`.
    flat_outline = False

    def halves_along(self, f: Feature, up: str, names: tuple[str, str]) -> tuple[float, float]:
        """How far its outline (``flat_outline``) reaches from its point along each of the two part's axes ``names``,
        standing facing ``up``."""
        raise DoesNotFitError(f"{f.id}: a {f.kind} has no outline of its own")

    def curved_truth(self, f: Feature, solid: Any, first: Array, second: Array) -> Any:
        """What it is standing round a side, on a ball or on a cone with its outline its own (``flat_outline``), given
        the box round it (``truth.Prism``) carried from as deep as it goes and the ways its outline's axes run there."""
        return solid

    def foot_depth(self, f: Feature) -> float:
        """How deep under its point it reaches of itself, standing round a side, on a ball or on a cone with its foot
        round: a whole ball's radius, centred on its point (revision 28, step 4's thirty-third part); none else."""
        return 0.0

    def side_foot_depth(self, f: Feature) -> float:
        """Round a side or on a cone's side: as on a ball (:meth:`foot_depth`), but where its foot follows its own curve
        there (a dome's, the ball it is half of: revision 28, step 4's thirty-eighth part)."""
        return self.foot_depth(f)

    def foot_radius(self, f: Feature) -> float:
        """Its round foot's radius (``round_foot``), standing round a side, on a ball or on a cone: a boss's or a
        cylinder's diameter's half."""
        return f.sizes["diameter"] / 2

    def standing_truth(self, f: Feature, rod: Any) -> Any:
        """What it is standing round a side, on a ball or on a cone with its foot round, given the rod (``truth.Prism``)
        as wide as its foot, carried from as deep as it goes out to its far end: that rod (a boss's, a cylinder's)."""
        return rod

    def side_truth(self, f: Feature, rod: Any) -> Any:
        """Round a side or on a cone's side: as on a ball (:meth:`standing_truth`), but where its foot follows its taper
        there (a cone's: revision 28, step 4's thirty-seventh part)."""
        return self.standing_truth(f, rod)

    def far_material(self, f: Feature) -> float:
        """The least of its own under its far end standing round a side, on a ball or on a cone: its height (a
        revolution's least under its +end: revision 28, step 4's forty-second part)."""
        return self.rise(f)

    def far_through(self, f: Feature) -> bool:
        """Whether every line down through its far end there runs right through it to its foot, so that what it stands
        on is under it too (a revolution's where its +end is all over its foot's stem)."""
        return True

    def stood_surface(self, f: Feature, key: tuple[str, int, str], p: Array, up: str,
                      oriented: tuple[Vec, Vec, Vec], part: _Part) -> None:  # fmt: skip
        """Standing round a side, on a ball or on a cone, its ball's surface kept, which takes things (a ball's, a
        dome's: revision 28, step 4's forty-fourth part), centred on its point ``p``, named as upright along ``up``,
        ``oriented`` as it stands; none, of a kind with no such surface."""
        return None

    def stood_side(self, f: Feature, key: tuple[str, int, str], p: Array, up: str, moved: Callable[[Array], Array],
                   square: bool, part: _Part) -> None:  # fmt: skip
        """Standing round a side, on a ball or on a cone, its tapered side kept, which takes things (a cone's: revision
        28, step 4's forty-fifth part), its foot's centre on its point ``p``, named as upright along ``up`` (``moved``:
        an upright direction as it stands; ``square``, as it is); none, of a kind with no such side."""
        return None

    def far_flare(self, f: Feature) -> tuple[float, float]:
        """Standing round a side, on a ball or on a cone, its far end wider than its foot (a cone's top: revision 28,
        step 4's forty-first part): its foot's radius and its length, past which what is under its far end is its own
        alone, down to its flank, as on a flat face (``_Flat.flare``); (0, 0) for none."""
        return 0.0, 0.0

    def bore_taper(self, f: Feature) -> tuple[float, float, float] | None:
        """Where its foot follows its taper (:meth:`taper_foot`) and it has a ring's bore, the bore's, as its outer
        rim's (a revolution's: revision 28, step 4's fortieth part); None where not."""
        return None

    def taper_foot(self, f: Feature) -> tuple[float, float, float] | None:
        """Round a side or on a cone's side, its foot follows its taper: its base's radius, its top's and its length
        (a cone's); None where it doesn't (the solver's own)."""
        return None

    def far_end(self, f: Feature) -> tuple[str, float, float] | None:
        """Its far end standing round a side, on a ball or on a cone with its foot round: its shape, its radius and
        its bore's (a disc, as wide as its foot); None where it has none (a cone come to a point)."""
        return "disc", self.foot_radius(f), 0.0

    def on_round(
        self, f: Feature, side: _Round, index: int, part: _Part, strict: bool
    ) -> list[Copy]:
        """Holes round a rod's side: at an angle round its axis (a circle of them), along it from its ends; a boss or a post standing round it (:func:`_standing_round`)."""
        raise DoesNotFitError("round a side, only holes, bosses and posts here")

    #: Cut into a round side square to the plane touching it, its floor flat: a keyway, a pocket (slot.md, pocket.md,
    #: "Round a side"), out of a bore too (:meth:`on_bore`).
    flat_round = False

    def on_bore(self, f: Feature, key: tuple[str, int, str], side: Any, index: int, part: Any,
                strict: bool) -> list[Any]:  # fmt: skip
        """A keyway or a pocket out of a bore (revision 28, step 4)."""
        raise DoesNotFitError(f"{f.id}: out of a bore, a hole, a keyway or a pocket")

    def standing_round(
        self, f: Feature, side: Any, index: int, part: Any, strict: bool
    ) -> list[Any]:
        """A standing feature round a rod's side (``generator._standing_round``)."""
        from forge_eval import generator

        return generator._standing_round(f, side, index, part, strict)

    def build_one(self, f: Feature, plan: Plan, part: _Part, strict: bool) -> None:
        """One item of a plan: its copies, its solids and the faces it makes or changes."""
        if f.on is None:
            _first(f, part)
            return
        host, face_name = f.on
        made: list[Copy] = []
        for host_copy in part.copies.get(host, []):
            key = (host, host_copy.index, face_name)
            everything = f.end is not None and f.end.face is None and not f.end.next
            up_to = f.end is not None and f.end.face is not None  # from a curved face too (item 2b's fourth step)
            if f.end is not None and key not in part.flats and key not in part.bores \
                    and not (f.end.next and (key in part.balls or key in part.cones)) \
                    and not ((everything or up_to) and (key in part.balls or key in part.cones or key in part.rounds)):  # fmt: skip
                # Through the next face also on a ball's surface or a cone's side, and through everything round a side
                # too (item 2b's third step); inside a bore, any (its fourth).
                raise DoesNotFitError(f"{f.id}: the generator ends a cut by a condition on a flat face, or through the "
                                      "next face or everything on a ball or a cone, or through everything round a "
                                      "side")  # fmt: skip
            if f.second is not None and key not in part.flats:
                raise DoesNotFitError(f"{f.id}: a second direction is square to a flat face")
            if key in part.flats:
                made += _on_flat(f, part.flats[key], len(made), part, strict)
            elif key in part.bores:
                made += _on_bore(f, key, part.bores[key], len(made), part, strict)
            elif key in part.rounds:
                made += _on_round(f, part.rounds[key], len(made), part, strict)
            elif key in part.balls:
                made += _on_ball(f, part.balls[key], len(made), part, strict)
            elif key in part.cones:
                made += _on_cone(f, part.cones[key], len(made), part, strict)
            elif key in part.ends:
                made += _on_round(f, part.ends[key], len(made), part, strict)
            elif key in part.floors:  # a pocket's floor round a rod's side (revision 28, step 4)
                made += _on_round_floor(f, part.floors[key], len(made), part, strict)
            else:
                raise DoesNotFitError(
                    f"{f.id}: {host} has no face {face_name} that takes things"
                )
            if f.end is not None and f.end.face is not None and key not in part.flats:
                # Up to a face from a curved face (item 2b's fourth step): each copy as deep as drawn, to its plane.
                _curved_depths_hold(f, made, part)
        part.copies[f.id] = made

    def shell(self, f: Feature, plan: Any, part: Any) -> None:
        """A shell, built (``generator._shell``)."""
        from forge_eval import generator

        generator._shell(f, plan, part)

    def rounding(self, f: Feature, plan: Any, part: Any, strict: bool) -> None:
        """A fillet or a chamfer, built (``generator._rounding``)."""
        from forge_eval import generator

        generator._rounding(f, plan, part, strict)

    def thread_on(self, f: Feature, plan: Any, part: Any, strict: bool) -> None:
        """A thread, built (``generator._thread_on``)."""
        from forge_eval import generator

        generator._thread_on(f, plan, part, strict)

    def sizes_hold(self, f: Feature) -> None:
        """That its sizes make a part (``generator._sizes_hold``)."""
        from forge_eval import generator

        generator._sizes_hold(f)

    def changes(self, f: Feature, plan: Any) -> Iterator[tuple[str, list[Feature]]]:
        """Each leaf of it and the changes of it a mutant tries (``generator._changes``)."""
        from forge_eval import generator

        return generator._changes(f, plan)

    def faces_of(self, f: Feature) -> tuple[str, ...]:
        """The faces of an item that may take things, by name (frame.md and each kind's page)."""
        return ()

    # ------------------------------------------------------------------
    # Published: asked of the feature another acts on
    # ------------------------------------------------------------------
    def round_box(self, f: Feature, target: Feature, copy: Any, which: str, size: float, part: Any,
                  host: Any, strict: bool, plan: Any) -> None:  # fmt: skip
        """A box's edges, rounded (``generator._round_box``)."""
        from forge_eval import generator

        generator._round_box(f, target, copy, which, size, part, host, strict, plan)

    def round_rod(self, f: Feature, target: Feature, copy: Any, which: str, size: float, part: Any,
                  host: Any, strict: bool, plan: Any) -> None:  # fmt: skip
        """A rod's rims, rounded (``generator._round_rod``)."""
        from forge_eval import generator

        generator._round_rod(f, target, copy, which, size, part, host, strict, plan)

    def round_cut(self, f: Feature, target: Feature, copy: Any, which: str, size: float, part: Any,
                  host: Any, strict: bool) -> None:  # fmt: skip
        """A cut's rims, rounded (``generator._round_cut``)."""
        from forge_eval import generator

        generator._round_cut(f, target, copy, which, size, part, host, strict)

    def earlier_vertical(self, f: Feature, target: Feature, plan: Any) -> float:
        """An earlier rounding of a box's vertical edges (``generator._earlier_vertical``)."""
        from forge_eval import generator

        return generator._earlier_vertical(f, target, plan)

    def standing_profile(
        self,
        f: Feature,
        index: int,
        base: Array,
        n: Array,
        face: _Flat,
        part: _Part,
        under: float,
    ) -> None:
        """An extrusion or a revolution standing on a face (extrusion.md, revolution.md), its foot run on a hair into it.

        An extrusion: its outline along the face's axes from its point, pushed
        out of the face its length; its +end that outline, over its length and
        the face's ``under`` material. A revolution: its half outline turned
        about the line out of the face through its point; its +end, where it has
        one, a disc or a ring over the least material under it in the
        revolution, and the face's too where every line down through it runs
        right through to the face.
        """
        assert f.outline is not None
        name, values = f.outline[0], dict(f.outline[1])
        shape = outline_of(name, values)
        up = _named(n)
        part.steps.append(
            Step(f.id, index, True, Turned(_t(base), _t(n), _sunk(shape, REACH)))
        )
        ends = _turned_ends(name, values)
        if "+end" in ends and (not face.turned or face.oriented is None):
            # On a turned item's far face, its far end turned with it (place.md, "A turned item's far face"); on a
            # turned item's side, the generator keeps none of its faces, as of a box or a rod there.
            height, inner, outer, least, through = ends["+end"]
            far = (f.id, index, "+end")
            part.flats[far] = _Flat(far, base + height * n, n.copy(), _flat_axes(up), "ring" if inner > 0 else "disc",
                                    (outer, outer), least + under if through else least,
                                    _exit_over(face, under) if through else None, inner=inner,
                                    turn=face.turn)  # fmt: skip

    def pin_sizes(self, rng: random.Random, across: float, length: float, wide: float) -> dict[str, float]:
        """A pin's sizes (generator._onto_pin): ``across`` (a rod's diameter; a post's length, its width up to
        ``wide``), and ``length`` along the way it stands."""
        if self.round_far_end:
            return {"diameter": across, self.stand_height: length}
        return {"length": across, "width": _q(rng.uniform(2.0, max(2.5, wide))), self.stand_height: length}

    def stand_flat(self, f: Feature, copy_index: int, p: Array, n: Array, e1: Array, e2: Array, face: _Flat,
                   part: _Part, strict: bool, feet: list[_Foot], k: int, beyond: frozenset[tuple[int, float]],
                   flush: frozenset[tuple[int, float]]) -> None:  # fmt: skip
        """One copy standing on a flat face, at ``p``: a box's, or a rod's (its far end a disc), over an overhang or flush with a hollow's wall as it is placed."""
        height = f.sizes[self.stand_height]
        if f.second is not None or f.start is not None:  # a second direction (schema 1.14), sunk into the face (1.16):
            # on through the face and out of the far one
            _through_its_face(f, copy_index, p, n, e1, e2, face, part, strict, feet[k], height, self.round_far_end)
            return
        (h1, h2), r = _footprint(f, face.axes)
        if beyond:
            _overhanging(
                f, copy_index, p, (e1, e2, n), (h1, h2), height, face, part, strict
            )
        else:
            part.steps.append(Step(f.id, copy_index, True, Prism(_t(p), _t(e1), _t(e2), _t(n), (h1, h2), r, 0.0,
                                                                 height), (REACH, 0.0)))  # fmt: skip
            if self.falls_flush and flush:
                _touches_falling_edges(f, p, (e1, e2, n), h1, height, flush, part)
        up = _named(n)
        # Over an overhang, only its own height (frame.md): under its far face the least, and nothing through.
        under = 0.0 if beyond else face.material_under(feet[k])
        if f.turn is not None or face.turned:
            # Turned in its face, or on a face turned with what it is on, it is turned so (place.md, "A turned item's
            # far face"): its far face takes things, turned with it, its own height and its host's material under it,
            # where its host has the same material under all of it; on any other, the least of its host's under its
            # foot (V2-stage4b-0c.md 3.3, step 5); a box's sides take things, turned with it ("A turned item's
            # faces"). On a turned item's side, the generator keeps none of its faces.
            if face.oriented is not None:
                return
            far = (f.id, copy_index, "+end" if self.round_far_end else up)
            turn = face.turn + (f.turn or 0.0)
            if self.round_far_end:
                part.flats[far] = _Flat(far, p + height * n, n.copy(), _flat_axes(up), "disc", (h1, h1),
                                        height + under, _exit_over(face, under), turn=turn)  # fmt: skip
                return
            if face.level and face.dome <= 0 and face.flare[1] <= 0:
                part.flats[far] = _Flat(far, p + height * n, n.copy(), _flat_axes(up), "rect", (h1, h2),
                                        height + face.material, face.exit, level=True, turn=turn)  # fmt: skip
            else:
                part.flats[far] = _Flat(far, p + height * n, n.copy(), _flat_axes(up), "rect", (h1, h2),
                                        height + under, _exit_over(face, under), turn=turn)  # fmt: skip
            if face.hollow is None and math.isinf(face.room):
                _turned_sides(part, f.id, copy_index, p, up, face.axes, (2 * h1, 2 * h2, height), turn)
            return
        if self.round_far_end:
            far = (f.id, copy_index, "+end")
            part.flats[far] = _Flat(far, p + height * n, n.copy(), _flat_axes(up), "disc", (h1, h1),
                                    height + under, _exit_over(face, under))  # fmt: skip
        else:
            _register_box(part, f.id, copy_index, p, up, face.axes, (2 * h1, 2 * h2, height),
                          under, None if beyond else _exit_over(face, under))  # fmt: skip
            if flush and not face.key[2].startswith("inner"):
                _pressed_sides(f, copy_index, p, (e1, e2, n), (h1, h2), height, face, part, flush, strict)
            if face.key[2].startswith("inner"):
                # Flush with an edge of a hollow's inside face, a side is pressed against the wall that rises
                # there: no face of the part, so nothing goes on it; nor on the wall where it is pressed, which
                # is no face of the part either (a cut's mouth there, carried on into what it takes for air,
                # would open into the box: generated part 319). What is on the wall already keeps clear of it.
                for j, end in flush:
                    side = ("+" if end > 0 else "-") + face.axes[j]
                    part.flats.pop((f.id, copy_index, side), None)
                    wall = part.flats.get((face.key[0], face.key[1], f"inner {side}"))
                    if wall is None:
                        continue
                    middle = p + end * (h1, h2)[j] * (e1, e2)[j] + 0.5 * height * n
                    across = {
                        face.axes[1 - j]: (h1, h2)[1 - j],
                        up[1]: 0.5 * height,
                    }
                    u, v = wall.axes
                    pressed = _Foot(
                        wall.frame.plane(middle),
                        (across[u], across[v]),
                        0.0,
                    )
                    if strict and not all(pressed.clear_of(o, GAP) for o in wall.taken):
                        raise DoesNotFitError(
                            f"{f.id} would be pressed against {wall.key} where something is"
                        )
                    wall.taken.append(pressed)

    def cut_solid(
        self,
        f: Feature,
        p: Array,
        e1: Array,
        e2: Array,
        n: Array,
        depth: float,
        face: _Flat,
    ) -> tuple[Prism | Pushed, float]:
        """What a cut takes away at ``p``, ``depth`` deep: its footprint's prism, or its outline of straight sides
        pushed so (:meth:`corners`); and its round radius (none)."""
        outline = self.own_outline(f, face.axes)
        if outline is not None:
            return Pushed(_t(p), _t(e1), _t(e2), _t(n), outline, -depth, 0.0), 0.0
        (h1, h2), r = _footprint(f, face.axes)
        return Prism(_t(p), _t(e1), _t(e2), _t(n), (h1, h2), r, -depth, 0.0), 0.0

    def stands(self, f: Feature) -> bool:
        """Whether it stands out of the face it is on (not a cut, nor letters cut into it)."""
        return not self.cut_out

    def marks(
        self,
        f: Feature,
        face: _Flat,
        at: tuple[float, float],
        half: tuple[float, float],
        corner: float,
        part: _Part,
    ) -> None:
        """What a copy at ``at`` leaves on the face it is on, besides what it covers: a cut, its mouth (through to the far face) or its floor."""
        if not self.cut_out:
            return
        if f.end is not None and f.end.face is None:
            return  # through everything: where it comes out, taken as it is made (_through_everything)
        # What it covers: turned, the box round its turned outline; else its own foot (a drawn outline's box is off
        # its point).
        foot = _Foot(at, half, corner) if f.turn is not None else self.foot_of(f, face, at)
        if f.depth is None and face.exit is not None:
            out = part.flats[face.exit]
            out.taken.append(_on_exit(face, out, foot))
        elif f.depth is not None:
            face.dug.append((foot, part.resolved.get(f.id, f.depth)))

    def limits(self, f: Feature) -> None:
        """Its own page's limits on its sizes, besides every size being more than 0: a :class:`DoesNotFitError` where one is broken."""

    def roundable(self, first: bool) -> tuple[str, ...]:
        """The edge sets the generator rounds on it: as the first body, or standing on a face."""
        return ()

    def edges_listed(self, target: Feature) -> bool:
        """Whether the generator rounds its edges one by one, each named by its two faces (schema 1.17): a box's."""
        return False

    #: Its edges are rounded last, from a stream of their own: the generator rounded none of them at first, and a seed
    #: that draws none stays as it was drawn.
    rounded_last = False

    def one_rim(self, target: Feature) -> bool:
        """Whether its ``vertical`` and ``top`` edges run on smoothly into each other: either names all of them (tab.md)."""
        return False

    def own_changes(
        self, f: Feature, plan: Plan
    ) -> Iterator[tuple[str, list[Feature]]]:
        """Its own ways of being made not quite as drawn (after its sizes, depth, recess and choices), each with its changed copies."""
        yield from ()

    def turned(self, angle: float) -> list[float]:
        """It turned round the side it stands round, a quarter or a half."""
        return [(angle + d) % 360.0 for d in (90.0, -90.0, 180.0)]

    def draw_new(
        self, rng: random.Random, face: _Flat, top: float, choices: dict[str, str]
    ) -> dict[str, float]:
        """A new standing kind's choices and sizes, drawn on a flat face (``top`` its largest size's scale): stage 4's kinds stage 2 didn't draw."""
        raise DoesNotFitError(f"a {self.key} isn't drawn as a new standing kind")

    def draw_on_flat(self, rng: random.Random, face: _Flat, top: float, sizes: dict[str, float],
                     choices: dict[str, str]) -> tuple[str, float, float] | None:  # fmt: skip
        """Its sizes and choices, drawn on a flat face (``top`` its largest size's scale), put in ``sizes`` and ``choices``; its recess (a hole's), or None: a block's or a post's here."""
        sizes["length"], sizes["width"] = (
            _q(rng.uniform(3, top * 2)),
            _q(rng.uniform(3, top * 2)),
        )
        sizes["height"] = _q(rng.uniform(2, 12))
        return None

    def may_hollow(self, body: Feature) -> bool:
        """Whether the generator hollows this first body (one with faces a shell may leave open)."""
        return True

    def floored(self, opened: set[str] | tuple[str, ...]) -> bool:
        """Whether a shell opened on ``opened`` has a floor (a wall opposite an opening)."""
        return any(OPPOSITE[o] not in opened for o in opened)

    def floor_opposite(self, body: Feature, opened: tuple[str, ...]) -> bool:
        """The same, of this one: a cone that comes to a point has no wall there."""
        return self.floored(opened)

    def hollow(self, f: Feature, body: Feature, plan: Plan, part: _Part, t: float, floor: float, opened: set[str],
               wall: Callable[[str], float]) -> None:  # fmt: skip
        """Its hollow, taken away just after it is made (shell.md): ``t`` its walls' thickness, ``floor`` its floor's, ``wall`` each face's."""
        raise DoesNotFitError(
            f"{f.id}: the generator hollows a block, a cylinder, a cone or a dome, not a {body.kind}"
        )

    def curved_sizes(self, rng: random.Random, radius: float) -> tuple[dict[str, float], float | None, float]:
        """Its sizes drawn on a ball's surface or a cone's side ``radius`` in radius there (item 3b's second and third
        steps), its depth (a hole's), and how far its foot reaches from its point."""
        raise DoesNotFitError(f"the generator doesn't put a {self.key} on a ball's surface or a cone's side")

    def standing_shell(
        self, rng: random.Random, body: Feature, up: str
    ) -> tuple[dict[str, float], tuple[str, ...]] | None:
        """A shell of it drawn standing on a face (V2-stage4b-0c.md, step 5.1), by its sizes and open faces, or None:
        a block's only."""
        return None

    def hollow_standing(self, f: Feature, body: Feature, plan: Plan, part: _Part, t: float, floor: float,
                        opened: set[str], wall: Callable[[str], float]) -> None:  # fmt: skip
        """Its hollow standing on a face (step 5.1): a block's only."""
        raise DoesNotFitError(
            f"{f.id}: the generator hollows its first body: a block, a cylinder, a cone or a dome"
        )

    def shell_opening(
        self, rng: random.Random, body: Feature
    ) -> tuple[float, tuple[str, ...], float]:
        """How a shell of it is opened: its walls' scale (``least``), the faces it leaves open, and how far it is across them."""
        raise DoesNotFitError(f"the generator doesn't hollow a {self.key}")

    def most_rounding(self, target: Feature, which: str) -> tuple[str, float]:
        """The most a rounding of its edge set ``which`` could be (and the set, where that one isn't there): a cut's rim, by its footprint."""
        if which == "bottom" and target.depth is None:
            which = "top"
        most = min(*(_footprint(target, ("x", "y"))[0]), 4.0)
        return which, most

    def rounded(self, f: Feature, target: Feature, copy: Copy, which: str, size: float, part: _Part,
                host: _Flat | None, strict: bool, plan: Plan) -> None:  # fmt: skip
        """A rounding ``f`` of its edges ``which`` on one copy of it (``target``): a cut's rim here."""
        assert host is not None
        _round_cut(f, target, copy, which, size, part, host, strict)

    def after_rounding(
        self, f: Feature, target: Feature, part: _Part, made: int, strict: bool
    ) -> None:
        """What a rounding of it leaves to do after every copy is rounded (a box's: drop what it covers)."""

    def round_mouth(self, target: Feature) -> bool:
        """Whether its mouth is a circle (a hole's, a round pocket's)."""
        return False

    def acts_on(self, f: Feature) -> tuple[str, ...]:
        """The items it acts on, by id, made before it: what it stands on or is cut into, what it changes and what that meets,
        the item whose face it is cut up to, and the one it takes the part as of."""
        found = [f.of, f.choices.get("where_meets"), None if f.on is None else f.on[0]]
        if f.end is not None:
            found += [f.end.as_of, None if f.end.face is None else f.end.face[0]]
        if f.rule is not None:
            named = f.rule.get("of", ()), f.rule.get("between", ()), f.rule.get("but_not", ())
            found += [name for one in named for name in ([one] if isinstance(one, str) else one)]
            found += [f.rule["round"]["item"]] if "round" in f.rule else []
        return tuple(dict.fromkeys(name for name in found if name))

"""What the spec checks ask of a kind of item: the ``checks`` role's protocol (V2-stage4b-0b-inventory.md, 2.3).

Each kind's module answers for its own kind (moved from ``checks.py`` at
stage 4b.0b's step 3); what is here is the default the kinds fall to.
"Published" answers are given by the item another acts on: the rounded
body, the threaded rod.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from forge_registry import reserved

from forge_spec.schema import KINDS, Category

if TYPE_CHECKING:
    from forge_spec.draft import Item, PartSpec
    from forge_spec.items.checks._common import Collect
    from forge_spec.placement import Layout
    from forge_spec.words import NumberedBrief


class SpecCheckKind:
    """One kind of item, as the spec checks read it."""

    #: The kind this entry is for.
    key = ""
    #: Whether its outline is turned about an axis, and checked as a revolution's is.
    turned = False
    #: Published: whether a thread may go on it.
    threadable = False

    @property
    def body(self) -> bool:
        """Whether it is a body (the part's first is its name in the brief)."""
        return KINDS[self.key].category is Category.BODY

    def physical(
        self, spec: PartSpec, item: Item, at: str, layout: Layout, c: Collect
    ) -> None:
        """What can't be made of it, or needs a person's decision, whatever the brief says (beyond a length of 0, which every kind's is)."""

    def held_words(self, item: Item, brief: NumberedBrief) -> tuple[int, ...]:
        """The number words in its own words that it holds by what it is, with no value of its own (a whole ball on a
        face is "half sunk" into it): they are used."""
        return ()

    # ------------------------------------------------------------------
    # Published: asked of the item another acts on
    # ------------------------------------------------------------------
    def rounding_limit(self, target: Item, which: str, layout: Layout) -> float | None:
        """The largest rounding that could fit on its edges ``which``, or None if it isn't settled here."""
        return None

    def bevel_limit(self, target: Item, which: str, bevel: bool, layout: Layout) -> float | None:
        """The largest rounding (``bevel``: bevel) that could fit on its edges ``which`` where a rounding's and a
        bevel's differ, within :meth:`rounding_limit` (a countersink's rim: a bevel no wider than its cone's slant, a
        rounding's round set back as far along it); None where they don't."""
        return None

    def runs_along(self, target: Item, which: str, size: float, bevel: bool) -> list[tuple[object, str, float, float]]:
        """How far a rounding (``bevel``: a bevel) of its edges ``which`` runs along each face another edge set's could
        run along from the other side: the face, which of its edges it runs from, how far, and how far apart the two
        edges are. A box's sides, a rod's and a tube's: between its two ends, its size, and its height."""
        from forge_spec.placement import edges_of, height_of

        height = height_of(target)
        if height is None:
            return []
        ends = ("+end", "-end", "+z", "-z")
        return [(side, end, size, height[0]) for a, b in edges_of(target.kind, which, "+z")
                for end, side in ((a, b), (b, a)) if end in ends and side not in ends]  # fmt: skip

    def end_bands(self, target: Item, end: str, size: float, bevel: bool) -> tuple[float, float] | None:
        """How far in over its flat ``end`` a rounding (``bevel``: a bevel) of its rims runs, from its outer rim and from
        its bore's, where its sides lean there; None where they stand square to it."""
        return None

    def rounds_whole(self, target: Item, which: str, bevel: bool, layout: Layout) -> bool:
        """Whether a rounding (``bevel``: a bevel) of its edges ``which`` as big as fits there (:meth:`rounding_limit`),
        taking all of a face beside them, is made: none is, but where its kind says so (edges.md)."""
        return False

    def joint_whole(self, target: Item, bevel: bool) -> bool:
        """Whether a rounding (a bevel) of its joint as big as fits there, all of its side or of the face beyond it
        (joint_room), is made: it is (a block's, a post's, a cone's), but where its kind says not (edges.md)."""
        return True

    def straight_side(self, item: Item) -> float | None:
        """How far its side rises square to its foot where that is less than all its height (a round-ended tab's, up to
        where its half-circle starts): a joint's rounding runs up no more of it; None where it is all of it."""
        return None

    def creased_foot(self, item: Item) -> float | None:
        """Standing on a ball, the radius of its foot where its foot's side, carried down to the ball (place.md), meets
        its own side at a crease (a cone's base: its side tapers on from there), which a rounding of its joint doesn't
        run over (_common.foot_band); None where its side runs on into its foot's (a rod's, a box's, a dome's)."""
        return None

    def edges_missing(
        self, target: Item, which: str, layout: Layout
    ) -> tuple[str, str] | None:
        """Why its edge set ``which`` names no edges at all, if it doesn't (docs/definitions/edges.md)."""
        if not self.body:
            return None
        from forge_spec.items.checks._common import base_edges_missing

        return base_edges_missing(target, which, layout)

    # Reserved (V2-stage4b-0b.md, 3 and 4): named and owned now, filled by the step named, never added then.

    @reserved("4b.0c")
    def migrations(self) -> tuple[Any, ...]:
        """Its fields' migrations from each earlier schema version, each proven oracle-equal across the corpus (item 14)."""
        raise NotImplementedError

    @reserved("4b.0d4")
    def classes(self, item: Item) -> dict[str, str]:
        """Its verification class per field and mode (item 18), in place of the kind's one ``verification``."""
        raise NotImplementedError

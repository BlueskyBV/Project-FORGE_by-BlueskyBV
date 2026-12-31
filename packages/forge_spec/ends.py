"""A cut's end condition: how far it goes into the material (4b.0c item 2a; V2-stage4b-0c.md, 3.5).

Today's: **blind** to a depth, **through all** the material under its
mouth, as each program's own model of the material defines it, and (item
2b's first step, schema 1.7) **through everything** made so far behind its
mouth and **up to a face**'s plane, which each program decides from its
own faces and boxes; (its second step, schema 1.8) **through the next**
face that covers it, as the shape says: the preview build finds how deep
that is and the spec records it (``reaches``), the solver and the planner
take that (or, until it is found, the material under its mouth, as through
all does: :class:`ThroughNext` is one), and the judge and the generator
each find it again on their own shapes. Every
program reads a cut's end through :func:`end_of`, so item 2b's conditions
(through the next face that covers it, up to a face, a vertex or a body,
an offset from a face, from one to another, symmetric about its face; in
two directions, from a stated start) are each one more kind here, read the
same way. The spec still writes them as ``depth`` (a length, or
``{"through": true}``) until the schema's 2.0 migration.
"""

from __future__ import annotations

from dataclasses import dataclass

from forge_units import Q

from .draft import Item, On, Start, Symmetric, Through, UpTo
from .values import Value

__all__ = ["Blind", "End", "ThroughAll", "ThroughEverything", "ThroughNext", "UpToFace", "end_of"]


@dataclass(frozen=True)
class Blind:
    """To a depth, measured from the face it is cut into."""

    depth: Value


@dataclass(frozen=True)
class ThroughAll:
    """Through all the material under its mouth (``"through": true``), as each program's model of it defines it."""

    through: Through


@dataclass(frozen=True)
class ThroughNext(ThroughAll):
    """On until it is out of the part all across its mouth for the first time, as the shape says
    (``"through_next": true``; schema 1.8, item 2b's second step). A through all to every program that reads its
    model of the material (until the preview has found how deep it goes, ``reaches``); the judge and the generator
    find it on their own shapes. Of the part as it stood once an item was made (``as_of``; schema 1.19), what was made
    since is left out in finding it; and through everything there was then is this too, on until it is out for the
    ``last`` time: what was made since may stand in its way past there."""

    @property
    def as_of(self) -> str:
        """The item once made the part is taken as, to find how deep it goes; "" for all that is made before it."""
        return self.through.as_of

    @property
    def last(self) -> bool:
        """Whether it goes on until it is out of the part for the last time, not the first."""
        return self.through.everything

    @property
    def reaches(self) -> float | None:
        """How deep the preview build found it goes (mm), as the spec records it; None until it is found."""
        return self.through.reaches


@dataclass(frozen=True)
class ThroughEverything:
    """Through all of the part made so far behind its mouth along its axis, cavities and all (``"through_all": true``;
    item 2b's first step): as far as everything made before it reaches."""

    through: Through


@dataclass(frozen=True)
class UpToFace:
    """Its floor in the plane of a flat face of an item made before it, square to the cut, ``offset`` back towards its
    mouth (item 2b's first step): as deep as that plane is from its point, less the offset."""

    face: On
    offset: Value | None
    up_to: UpTo


End = Blind | ThroughAll | ThroughEverything | UpToFace


def end_of(item: Item) -> End | None:
    """A cut's end condition; None for an item with no depth (what stands, or a cut whose depth isn't given)."""
    depth = item.get("depth")
    if isinstance(depth, Through):
        if depth.next or depth.as_of:
            return ThroughNext(depth)
        return ThroughEverything(depth) if depth.everything else ThroughAll(depth)
    if isinstance(depth, UpTo):
        return UpToFace(depth.face, depth.offset, depth)
    if isinstance(depth, Value):
        start = item.get("start")
        if not isinstance(item.get("second"), Symmetric) and not isinstance(start, Start):
            return Blind(depth)
        # Its depth half each way from its face (schema 1.15); from its mouth off its face, so much less into the face
        # (schema 1.16).
        deep = depth.made_in("mm") / (2 if isinstance(item.get("second"), Symmetric) else 1)
        if isinstance(start, Start):
            deep -= start.offset.made_in("mm")
        return Blind(Value(Q(deep, "mm"), depth.provenance))
    return None

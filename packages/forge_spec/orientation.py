"""The part turned: the first body's ``orientation`` (schema 1.12; V2-stage4b-0c.md, 3.3, revision 17; frame.md, "The
part turned").

The whole part is drafted as it stands before it is turned, and the solver
lays it out so; this is the solver's own reckoning of the turn, from the
definitions, for what it says of the part as turned: which way a face of it
points, and the words and views. Each other program reckons it its own way
(R2).

>>> from forge_spec.draft import Choice, Turn
>>> from forge_spec.values import Provenance, Value
>>> from forge_units import Q
>>> said = Provenance("assumed", reason="a test")
>>> motion = turn_of((Turn(Choice("y", said), Value(Q(-90, "deg"), said)),))
>>> motion.vector((0.0, 0.0, 1.0)), pointing(motion, "-z")
((-1.0, 0.0, 0.0), '+x')
"""

from __future__ import annotations

from collections.abc import Sequence

from .draft import Item, Orientation, PartSpec, Turn
from .frames import Rigid, Vec, axis, cos_sin, name_of

__all__ = ["first_body", "pointing", "turn_of", "turned", "turns_said", "upright"]


def first_body(spec: PartSpec) -> Item | None:
    """The body whose orientation turns the whole part: the first body, the one with an orientation and neither an
    ``on`` nor an ``at`` (a body at its own place turns itself alone, schema 1.13); None where the part isn't turned."""
    return next((item for item in spec.items if isinstance(item.get("orientation"), Orientation)
                 and item.get("at") is None), None)  # fmt: skip


def turn_of(turns: Sequence[Turn]) -> Rigid:
    """The motion of the turns, in order, each about one of the part's axes through the origin, anticlockwise seen from
    its + end; a quarter turn exactly (frames.cos_sin)."""
    found = Rigid.identity()
    for turn in turns:
        c, s = cos_sin(turn.angle.made_in("deg"))
        found = Rigid.turn_about((0.0, 0.0, 0.0), axis(turn.about.value), c, s).after(found)
    return found


def turned(spec: PartSpec) -> Rigid | None:
    """How the whole part is turned: its first body's orientation's motion, or None where it has none."""
    body = first_body(spec)
    orientation = body.get("orientation") if body is not None else None
    return turn_of(orientation.turns) if isinstance(orientation, Orientation) else None


def pointing(motion: Rigid, direction: str) -> str | None:
    """Where a direction of the part as drafted (``"+z"``) points as it is turned: a direction's name where it is one
    of the part's, else None."""
    moved = motion.vector(axis(direction))
    return name_of(_snapped(moved))


def _snapped(v: Vec) -> Vec:
    """A unit vector within rounding of one of the part's axes, made exactly it (a turn of 45 degrees twice)."""
    for k in range(3):
        if abs(abs(v[k]) - 1.0) <= 1e-9 and all(abs(v[j]) <= 1e-9 for j in range(3) if j != k):
            found = [0.0, 0.0, 0.0]
            found[k] = 1.0 if v[k] > 0 else -1.0
            return (found[0], found[1], found[2])
    return v


def turns_said(orientation: Orientation) -> str:
    """The turns in words: "90 degrees about y, then 30 degrees about z"."""
    return ", then ".join(f"{turn.angle.nominal_in('deg'):g} degrees about {turn.about.value}"
                          for turn in orientation.turns)  # fmt: skip


def upright(spec: PartSpec) -> PartSpec:
    """The spec as drafted, not turned: its first body without its orientation (what the preview builds to find how
    deep a cut goes, its mouth where the layout has it)."""
    from dataclasses import replace

    body = first_body(spec)
    if body is None:
        return spec
    plain = replace(body, fields={k: v for k, v in body.fields.items() if k != "orientation"})
    return replace(spec, items=tuple(plain if item is body else item for item in spec.items))


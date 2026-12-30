"""An item with one of its values a little more, or a little less: what a value no surface of the part can be measured by is
told from (docs/V2-stage4b-0d1.md, 7).

A leaf is named as the checks name it (:func:`~.items.compile._common.leaves`):
``depth``, ``counterbore.diameter``, ``place.x``, ``place.pattern.row.pitch``.
A choice has other choices to be told from (:mod:`.telling`); this is a
number's: a size, a distance, an angle, a count.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from forge_spec.draft import (
    PATTERN_ANGLES,
    AxisPosition,
    Counterbore,
    Countersink,
    Item,
    Pattern,
    Place,
    Start,
    UpTo,
)
from forge_spec.values import Count, Provenance, Source, Value
from forge_units import DIMENSIONLESS, Q

__all__ = ["is_angle", "varied"]

#: The axes a place names a position along: the part's, or its face's own.
_AXES = ("x", "y", "z", "u", "v")
#: Where a varied value that the spec doesn't give (a centred item's distance from the middle) is from.
_NOBODY_S = Provenance(Source.ASSUMED, reason="the judge's, to tell the spec's from")


def _value(value: Value, by: float, least: float | None = 0.0) -> Value | None:
    """A value made ``by`` more (mm, or degrees of an angle); None where that is no more than ``least``."""
    unit = "deg" if value.quantity.unit.dimension == DIMENSIONLESS else "mm"
    made = value.made_in(unit) + by
    if least is not None and made <= least + 1e-6:
        return None
    return replace(value, quantity=Q(made, unit), tolerance=None)


def _position(at: AxisPosition, by: float) -> AxisPosition | None:
    if at.distance is None:  # centred
        return replace(at, mode="offset", distance=Value(Q(by, "mm"), at.provenance or _NOBODY_S))
    moved = _value(at.distance, by, None if at.mode == "offset" else -1e-3)
    return None if moved is None else replace(at, distance=moved)


def _pattern(pattern: Pattern, name: str, by: float) -> Pattern | None:
    if name in pattern.values:
        moved = _value(pattern.values[name], by, None if name in PATTERN_ANGLES else 0.0)
        return None if moved is None else replace(pattern, values={**pattern.values, name: moved})
    if name in pattern.counts:
        n = pattern.counts[name].n + (1 if by > 0 else -1)
        return None if n < 1 else replace(pattern, counts={**pattern.counts, name: replace(pattern.counts[name], n=n)})
    return None


def _place(place: Place, rest: str, by: float) -> Place | None:
    if rest in _AXES:  # one it doesn't name is centred
        moved = _position(place.axes.get(rest) or AxisPosition("centred", None, None, "centre", None), by)
        return None if moved is None else replace(place, axes={**place.axes, rest: moved})
    angles = {"angle": place.angle, "turn": place.turn, "latitude": place.latitude}
    given = angles.get(rest)
    if given is not None:
        turned = {**angles, rest: _value(given, by, None)}
        return replace(place, angle=turned["angle"], turn=turned["turn"], latitude=turned["latitude"])
    if rest.startswith("pattern.") and place.pattern is not None:
        pattern = _pattern(place.pattern, rest.split(".", 2)[2], by)
        return None if pattern is None else replace(place, pattern=pattern)
    return None


def varied(item: Item, leaf: str, by: float) -> Item | None:
    """``item`` with the value of one of its leaves ``by`` more: in mm, in degrees of an angle, one more (or fewer) of a
    count; None where that leaf has no number, or none so made (a size of nothing)."""
    name, _, rest = leaf.partition(".")
    field: Any = item.get(name)
    if field is None and name == "place":
        field = Place({}, None, None, None, None)
    changed: Any = None
    if isinstance(field, Value) and not rest:
        changed = _value(field, by)
    elif isinstance(field, Count) and not rest:
        n = field.n + (1 if by > 0 else -1)
        changed = replace(field, n=n) if n >= 1 else None
    elif isinstance(field, Counterbore) and rest:
        wide, deep = _value(field.diameter, by), _value(field.depth, by)
        changed = (replace(field, diameter=wide) if rest == "diameter" and wide is not None else
                   replace(field, depth=deep) if rest == "depth" and deep is not None else None)  # fmt: skip
    elif isinstance(field, Countersink) and rest:
        wide, open_ = _value(field.diameter, by), _value(field.angle, by)
        changed = (replace(field, diameter=wide) if rest == "diameter" and wide is not None else
                   replace(field, angle=open_) if rest == "angle" and open_ is not None else None)  # fmt: skip
    elif isinstance(field, UpTo) and not rest:
        offset = Value(Q(by, "mm"), field.provenance) if field.offset is None and by > 0 else (
            None if field.offset is None else _value(field.offset, by, -1e-3))  # fmt: skip
        changed = None if offset is None else replace(field, offset=offset)
    elif isinstance(field, Start) and rest in ("", "offset"):
        offset = _value(field.offset, by, None)
        changed = None if offset is None else replace(field, offset=offset)
    elif isinstance(field, Place) and rest:
        changed = _place(field, rest, by)
    return None if changed is None else replace(item, fields={**item.fields, name: changed})


def is_angle(item: Item, leaf: str) -> bool:
    """Whether a leaf is an angle (varied by degrees), not a length or a count."""
    name, _, rest = leaf.partition(".")
    field: Any = item.get(name)
    if isinstance(field, Place):
        value: Any = (field.pattern.values.get(rest.split(".", 2)[2]) if rest.startswith("pattern.") and field.pattern
                      else getattr(field, rest, None))  # fmt: skip
    else:
        value = getattr(field, rest, None) if rest else field
    return isinstance(value, Value) and value.quantity.unit.dimension == DIMENSIONLESS

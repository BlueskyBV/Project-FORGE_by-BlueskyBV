"""What the spec checks read of an outline's edges: how big a rounding (a bevel) of an extrusion's, a cone's, a dome's or a
revolution's may be, and how far one runs along the faces beside it (V2-stage4b-0c.md 3.5, revision 28, step 4's
seventy-eighth part).

An extrusion's ends are its outline: a rounding of their edges leaves the outline moved in by its size
(:func:`forge_spec.outline.inset`), and one of its edges along it the outline with its corners rounded
(:func:`~forge_spec.outline.rounded`). A cone, a dome and a revolution are a half outline turned: a rounding of an end's rim
runs along the end and along the side next to it as far as its ball touches them, or a bevel's legs lie
(:func:`~forge_spec.outline.turned_rim_setbacks`), which must leave some of each.
"""

from __future__ import annotations

import math

from forge_numeric import scalar as fs

from forge_spec.draft import Choice, EdgeSet, Item, Profile
from forge_spec.edge_names import by_corners
from forge_spec.items.checks._common import outline_corners, size_of
from forge_spec.outline import (
    Arc,
    Line,
    Shape,
    _long,
    _most,
    inset_limit,
    rounded_at,
    rounded_limit,
    turned_extremes,
    turned_rim_setbacks,
    turned_rims,
)
from forge_spec.placement import Layout, mm
from forge_spec.values import Value

__all__ = ["cone_section", "dome_section", "extrusion_limit", "outline_of", "turned_bands", "turned_limit", "turned_runs"]


def outline_of(target: Item) -> Shape | None:
    """An extrusion's outline, or a revolution's half outline."""
    profile = target.get("profile")
    return Shape.of_profile(profile) if isinstance(profile, Profile) else None


def cone_section(target: Item) -> Shape | None:
    """A cone's half outline: its distance from its axis, and its height up it."""
    base, top, length = (size_of(target, n) for n in ("base_diameter", "top_diameter", "length"))
    if base is None or top is None or length is None or base <= 0.0 or length <= 0.0:
        return None
    points = [(0.0, 0.0), (base / 2, 0.0), *([(top / 2, length)] if top > 0.0 else []), (0.0, length)]
    return Shape(tuple(Line(a, b) for a, b in zip(points, [*points[1:], points[0]], strict=True)))


def dome_section(target: Item) -> Shape | None:
    """A dome's half outline: its flat face across its axis, and its curve up to its pole; None for a whole ball."""
    diameter, portion = size_of(target, "diameter"), target.get("portion")
    if diameter is None or diameter <= 0.0 or not isinstance(portion, Choice) or portion.value != "upper_half":
        return None
    r = diameter / 2
    return Shape((Line((0.0, 0.0), (r, 0.0)), Arc((0.0, 0.0), r, 0.0, math.pi / 2), Line((0.0, r), (0.0, 0.0))))


def extrusion_limit(target: Item, which: str, bevel: bool, layout: Layout) -> float | None:
    """The largest rounding (``bevel``: bevel) of an extrusion's edges ``which`` that leaves some of every face beside
    them: along it, its outline's corners all rounded; round an end, its outline (its corners as a rounding of its
    edges along it leaves them) moved in, and its length; all of them, each, and half its length."""
    shape, length = outline_of(target), size_of(target, "length")
    if shape is None or length is None:
        return None
    if which == "vertical":
        return rounded_limit(shape, bevel)
    if which == "all":
        return min(rounded_limit(shape, bevel), inset_limit(shape), length / 2)
    if which not in ("top", "bottom") and not by_corners(which):
        return None
    others: dict[int, tuple[float, bool]] = {}  # its corners rounded by other roundings
    for other in layout.items.values():
        edges = other.get("edges")
        size = other.get("size") or other.get("radius")
        if not isinstance(edges, EdgeSet) or edges.of != target.id or not isinstance(size, Value):
            continue
        if which == edges.which and by_corners(which):  # (those after it are held to it, not it to them)
            break
        if edges.which == "vertical" or by_corners(edges.which):
            others.update(dict.fromkeys(outline_corners(target, edges.which) or (), (mm(size), other.get("size") is not None)))
    if by_corners(which):
        mine = outline_corners(target, which)
        return None if mine is None else rounded_limit(shape, bevel, mine, others)
    return min(inset_limit(rounded_at(shape, others) or shape), length)


def _fits(shape: Shape, ends: tuple[bool, ...], size: float, bevel: bool) -> bool:
    """Whether a rounding of a turned outline's ends' rims leaves some of each end and of each side next to it."""
    taken: dict[int, float] = {}
    for top in ends:
        rims = turned_rim_setbacks(shape, top, size, bevel)
        if rims is None:
            return False
        if rims and sum(along for along, _, _ in rims) >= _end_long(shape, top) - 1e-12:
            return False
        for _, down, n in rims:
            taken[n] = taken.get(n, 0.0) + down
    return all(down < _long(shape.pieces[n]) - 1e-12 for n, down in taken.items())


def _end_long(shape: Shape, top: bool) -> float:
    """How far a turned outline's end runs across its axis: a disc's radius, a ring's breadth."""
    (_, low), (_, high) = shape.box()
    at = high if top else low
    return max((fs.dist(q.a, q.b) for q in shape.pieces
                if isinstance(q, Line) and abs(q.a[1] - at) <= 1e-9 and abs(q.b[1] - at) <= 1e-9), default=0.0)  # fmt: skip


_ENDS = {"top": (True,), "bottom": (False,), "both": (True, False)}


def turned_limit(shape: Shape | None, which: str, bevel: bool) -> float | None:
    """The largest rounding (``bevel``: bevel) of a turned outline's ends' rims that leaves some of every face beside
    them."""
    ends = _ENDS.get(which)
    if shape is None or ends is None:
        return None
    (_, low), (wide, high) = shape.box()
    return _most(lambda size: _fits(shape, ends, size, bevel), max(wide, high - low))


def turned_bands(shape: Shape | None, end: str, size: float, bevel: bool) -> tuple[float, float] | None:
    """How far in over a turned outline's flat end a rounding (``bevel``: a bevel) of its rims runs, from its outer rim
    and from its bore's (0 where that is no edge)."""
    if shape is None or end not in ("+end", "-end"):
        return None
    found = turned_extremes(shape, end == "+end")
    backs = turned_rim_setbacks(shape, end == "+end", size, bevel)
    if found is None or not backs:
        return None
    rims = turned_rims(shape, end == "+end") or []
    bands = dict(zip(rims, (along for along, _, _ in backs), strict=True))
    return bands.get(found[2], 0.0), bands.get(found[1], 0.0) if found[1] > 0.0 else 0.0


def turned_runs(shape: Shape | None, which: str, size: float,
                bevel: bool) -> list[tuple[object, str, float, float]]:  # fmt: skip
    """How far a rounding (``bevel``: a bevel) of a turned outline's ends' rims runs down each side next to them: the
    side (its place in the outline), the end, how far, and how long the side is
    (:meth:`~forge_spec.items.checks.protocol.SpecCheckKind.runs_along`)."""
    found: list[tuple[object, str, float, float]] = []
    if shape is None:
        return found
    for top in _ENDS.get(which, ()):
        for _, down, n in turned_rim_setbacks(shape, top, size, bevel) or []:
            found.append((n, "+end" if top else "-end", down, _long(shape.pieces[n])))
    return found

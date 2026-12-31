"""Edges named one by one (schema 1.17; V2-stage4b-0d2.md 3).

A rounding's edge set is a name (a block's ``vertical``, a rod's ``top``) or a list of single edges:

- a box-like item's, each by the two faces it lies between, written together: ``["+x+z"]``, the edge between the item's
  +x face and its +z one;
- an extrusion's along its axis, each by the corner of its outline it runs from, as the profile gives it:
  ``[[0, 10], [40, 10]]``.

Read, a list is one text, each edge spelled one way and all in one order (``"+x-y,+x+z"``; ``"(0.0,10.0),(40.0,10.0)"``),
so that an edge set is one word wherever it is compared, kept or said.

>>> read_edges(["+z+x", "-y+x"])
'+x-y,+x+z'
>>> faces_of("+x-y,+x+z")
(('+x', '-y'), ('+x', '+z'))
>>> corners_of(read_edges([[40, 10], [0, 10]]))
((0.0, 10.0), (40.0, 10.0))
>>> faces_of("vertical"), corners_of("vertical")
((), ())
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

__all__ = [
    "EdgeNameError",
    "by_corners",
    "by_faces",
    "corners_of",
    "drafted",
    "faces_of",
    "one_by_one",
    "read_edges",
    "said",
]

_EDGE = re.compile(r"^([+-][xyz])([+-][xyz])$")
Point = tuple[float, float]


class EdgeNameError(ValueError):
    """An edge's name that names none: what it should say."""


def by_faces(which: str) -> bool:
    """Whether an edge set is a list of edges named by their faces."""
    return which[:1] in ("+", "-") and which[:1] != ""


def by_corners(which: str) -> bool:
    """Whether an edge set is a list of edges named by their outline's corners."""
    return which[:1] == "("


def one_by_one(which: str) -> bool:
    """Whether an edge set is a list of single edges."""
    return by_faces(which) or by_corners(which)


def faces_of(which: str) -> tuple[tuple[str, str], ...]:
    """The two faces each edge lies between, of a list of edges named by them; none for any other edge set."""
    return tuple((name[:2], name[2:]) for name in which.split(",")) if by_faces(which) else ()


def corners_of(which: str) -> tuple[Point, ...]:
    """The outline's corner each edge runs from, of a list of edges named by them; none for any other edge set."""
    if not by_corners(which):
        return ()
    pairs = (pair.split(",") for pair in which[1:-1].split("),("))
    return tuple((float(a), float(b)) for a, b in pairs)


def drafted(which: str) -> str | list[str] | list[list[float]]:
    """An edge set as a draft gives it: its name, or the list of its edges."""
    if by_corners(which):
        return [list(p) for p in corners_of(which)]
    return [a + b for a, b in faces_of(which)] or which


def read_edges(given: Sequence[object]) -> str:
    """A draft's list of edges, as its edge set's one word."""
    if not given:
        raise EdgeNameError('name at least one edge, by the two faces it lies between: ["+x+z"]')
    if all(isinstance(edge, (list, tuple)) for edge in given):
        return _read_corners(given)
    found: set[tuple[str, str]] = set()
    for name in given:
        read = _EDGE.fullmatch(name) if isinstance(name, str) else None
        if read is None:
            raise EdgeNameError(
                f'an edge is named by the two faces it lies between, "+x+z" (an extrusion\'s by its outline\'s corner, '
                f"[x, y]), not {name!r}"
            )
        a, b = sorted(read.groups(), key=lambda face: face[1])
        if a[1] == b[1]:
            raise EdgeNameError(
                f"{a} and {b} are the same face"
                if a == b
                else f"{a} and {b} are opposite one another: no edge lies between them"
            )
        if (a, b) in found:
            raise EdgeNameError(f"the edge {a}{b} is listed twice")
        found.add((a, b))
    return ",".join(a + b for a, b in sorted(found, key=_in_order))


def _in_order(edge: tuple[str, str]) -> tuple[str, str, str, str]:
    a, b = edge
    return a[1], b[1], a[0], b[0]


def _read_corners(given: Sequence[object]) -> str:
    found: set[Point] = set()
    for corner in given:
        assert isinstance(corner, (list, tuple))
        if len(corner) != 2 or not all(
            isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) for c in corner
        ):
            raise EdgeNameError(f"an outline's corner is a point of it, [x, y], not {corner!r}")
        point = (float(corner[0]) + 0.0, float(corner[1]) + 0.0)
        if point in found:
            raise EdgeNameError(f"the corner {_point(point)} is listed twice")
        found.add(point)
    return ",".join(f"({x!r},{y!r})" for x, y in sorted(found))


def _point(p: Point) -> str:
    return f"({p[0]:g}, {p[1]:g})"


def said(which: str) -> str:
    """An edge set as a sentence says it: "vertical edges"; "edge between +x and +z"; "edges between +x and +y, and
    between +x and -y"; "edges at its outline's corners (0, 10) and (40, 10)"."""
    corners = [_point(p) for p in corners_of(which)]
    if corners:
        where = corners[0] if len(corners) == 1 else ", ".join(corners[:-1]) + f" and {corners[-1]}"
        return f"edge at its outline's corner {where}" if len(corners) == 1 else f"edges at its outline's corners {where}"
    one = [f"between {a} and {b}" for a, b in faces_of(which)]
    if not one:
        return f"{which} edges"
    return f"edge {one[0]}" if len(one) == 1 else f"edges {', '.join(one[:-1])}, and {one[-1]}"

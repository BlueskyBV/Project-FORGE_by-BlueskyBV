"""The corners of a shape whose faces make more than one fan: where it only touches itself, at a point.

Round a corner of a sound solid its faces follow one another, each joined to the next through an edge that ends there,
once round. Where two such rounds share the corner, the solid meets itself with no thickness: no file format carries it
and nothing can be printed or machined as it. A face may come to a corner more than once (a ball between two holes whose
rims touch at one point of it, V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-fifth part): each time is one step of
one round, so what is followed is the ends of the edges at the corner, joined in twos by each sector of a face between
them, never the faces. A face's sectors are told apart in its own parameters: its edges' ends there, sorted round the
place, its inside on the left of each it leaves by.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

from forge_numeric import scalar as fs
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.collections import (
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as TopTools_IndexedMapOfShape,
)
from OCP.Geom2dAdaptor import Geom2dAdaptor_Curve
from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_FORWARD,
    TopAbs_REVERSED,
    TopAbs_VERTEX,
)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS

__all__ = ["corners_in_pieces"]

#: How near two edges' ends are on a face to be at one place of it, times the corner's tolerance, and the least that is.
_ONE_PLACE, _LEAST = 10.0, 1e-6
#: How far along each edge from a corner its way round it is read, of the shortest there.
_ALONG = 0.02
#: Two edges leaving a corner are told apart where, as far along them, they are farther from each other than this many
#: times what both are held to.
_TOLD = 4.0

#: An edge's end: the edge's number, and whether it is its last.
_End = tuple[int, bool]
#: One use of an edge by a face that starts or ends at a corner: which end that is, whether it starts there, the edge.
_Use = tuple[_End, bool, Any]


class _Joined:
    """Ends of edges joined in sets."""

    def __init__(self) -> None:
        self.parent: dict[_End, _End] = {}

    def root(self, end: _End) -> _End:
        self.parent.setdefault(end, end)
        while self.parent[end] != end:
            self.parent[end] = end = self.parent[self.parent[end]]
        return end

    def join(self, one: _End, other: _End) -> None:
        self.parent[self.root(one)] = self.root(other)


def corners_in_pieces(shape: Any) -> list[Any]:
    """The vertices of a shape whose faces make more than one fan. Where a face's sectors at one can't be told apart,
    they are taken as joined to each other: none is said to be in pieces that isn't."""
    numbers, places, faces = (TopTools_IndexedMapOfShape() for _ in range(3))
    TopExp.MapShapes_s(shape, TopAbs_FACE, faces)
    joined: dict[int, _Joined] = {}
    for f in range(1, faces.Extent() + 1):
        face = TopoDS.Face(faces.FindKey(f).Oriented(TopAbs_FORWARD))
        for corner, uses in _by_corner(face, numbers, places).items():
            ends = joined.setdefault(corner, _Joined())
            for sector in _sectors(face, places.FindKey(corner), uses):
                for one, other in itertools.pairwise(sector):
                    ends.join(one, other)
    found = []
    for corner, ends in joined.items():
        for number, last in list(ends.parent):  # an edge that is a point (a cone's apex) goes nowhere
            if BRep_Tool.Degenerated_s(TopoDS.Edge(numbers.FindKey(number))) and (number, not last) in ends.parent:
                ends.join((number, last), (number, not last))
        if len({ends.root(end) for end in list(ends.parent)}) > 1:
            found.append(TopoDS.Vertex(places.FindKey(corner)))
    return found


def _by_corner(face: Any, numbers: Any, places: Any) -> dict[int, list[_Use]]:
    """The uses a face makes of its edges, by the corner each starts or ends at."""
    found: dict[int, list[_Use]] = {}
    explorer = TopExp_Explorer(face, TopAbs_EDGE)
    while explorer.More():
        edge = TopoDS.Edge(explorer.Current())
        explorer.Next()
        if edge.Orientation() not in (TopAbs_FORWARD, TopAbs_REVERSED):
            continue  # a line on the face, not its bound
        number = numbers.Add(edge)
        plain = TopoDS.Edge(edge.Oriented(TopAbs_FORWARD))
        for last, vertex in ((False, TopExp.FirstVertex_s(plain)), (True, TopExp.LastVertex_s(plain))):
            if not vertex.IsNull() and vertex.ShapeType() == TopAbs_VERTEX:
                starts = last == (edge.Orientation() == TopAbs_REVERSED)
                found.setdefault(places.Add(vertex), []).append(((number, last), starts, edge))
    return found


def _sectors(face: Any, vertex: Any, uses: list[_Use]) -> list[list[_End]]:
    """The ends of edges at a corner of a face, those of each sector of the face there together: two of each, or all of
    them as one where they can't be told apart."""
    together = [[end for end, _, _ in uses]]
    if len(uses) <= 2:
        return together
    surface = BRepAdaptor_Surface(face, False)
    near = max(_ONE_PLACE * BRep_Tool.Tolerance_s(TopoDS.Vertex(vertex)), _LEAST)
    du, dv = surface.UResolution(near), surface.VResolution(near)
    if not (du > 0.0 and dv > 0.0):
        return together
    curves = []
    for end, _, edge in uses:
        curve = BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)
        if curve is None:
            return together
        t0, t1 = BRep_Tool.Range_s(edge, face)
        curves.append((Geom2dAdaptor_Curve(curve), *((t1, t0) if end[1] else (t0, t1))))
    at = [curve.Value(t) for curve, t, _ in curves]
    left, sectors = list(range(len(uses))), []
    while left:
        here = [k for k in left if abs(at[k].X() - at[left[0]].X()) <= du and abs(at[k].Y() - at[left[0]].Y()) <= dv]
        left = [k for k in left if k not in here]
        if len(here) == 2:
            sectors.append([uses[k][0] for k in here])
            continue
        turns = _turns([uses[k][2] for k in here], [curves[k] for k in here], at[here[0]], du, dv)
        if turns is None:
            return together
        round_it = [k for _, k in sorted(zip(turns, here, strict=True))]
        starts = [uses[k][1] for k in round_it]
        if any(a == b for a, b in zip(starts, [*starts[1:], starts[0]], strict=True)):
            return together
        first = starts.index(True)
        round_it = [*round_it[first:], *round_it[:first]]
        sectors += [[uses[a][0], uses[b][0]] for a, b in zip(round_it[::2], round_it[1::2], strict=True)]
    return sectors


def _turns(edges: list[Any], curves: list[Any], at: gp_Pnt2d, du: float, dv: float) -> list[float] | None:
    """Which way each edge leaves a place of a face, in its parameters (radians), read as far along each; None where two
    can't be told apart, or one is a point. (A boss's rim touching a plate's edge, read back from STEP, had there an edge
    1.7e-8 mm long of each: which of the two leaves the corner on which side isn't to be read so near.)"""
    speeds, lengths, held_to = [], [], 0.0
    for edge, (_, t0, t1) in zip(edges, curves, strict=True):
        if BRep_Tool.Degenerated_s(edge):
            return None
        p, d = gp_Pnt(), gp_Vec()
        BRepAdaptor_Curve(edge).D1(t0, p, d)
        speeds.append(d.Magnitude())
        lengths.append(d.Magnitude() * abs(t1 - t0))
        held_to = max(held_to, BRep_Tool.Tolerance_s(edge))
    along = _ALONG * min(lengths)
    if along <= 0.0:
        return None
    found = []
    for (curve, t0, t1), speed in zip(curves, speeds, strict=True):
        there = curve.Value(t0 + math.copysign(along / speed, t1 - t0))
        found.append(fs.atan2((there.Y() - at.Y()) / dv, (there.X() - at.X()) / du))
    row = sorted(found)
    if any((b - a) * along <= _TOLD * held_to for a, b in zip(row, [*row[1:], row[0] + 2 * math.pi], strict=True)):
        return None
    return found

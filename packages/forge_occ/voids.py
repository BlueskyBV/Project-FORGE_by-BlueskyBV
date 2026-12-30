"""Whether a solid's shells lie in one another as they say: its hollows inside it, none in another.

OpenCascade asks where one corner of a hollow lies, and of the point of a cone's
hollow, on the axis of the cone round it, says it is outside: its own check
calls a sealed hollow cone read back from STEP invalid, every shell of it
sound. So every corner is asked, and one inside is enough: a hollow that isn't
inside has none.
"""

from __future__ import annotations

from typing import Any

from OCP.BRep import BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d, BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_IN
from OCP.TopoDS import TopoDS

from .occt import INTEGRATION, shells, solids, vertices

__all__ = ["corner_in", "nested", "only_misread", "signed_volume"]

#: A point this close to a solid's surface is on it (mm).
_ON = 1e-6


def signed_volume(shape: Any) -> float:
    """What a shape goes round: less than nought where it is turned inside out, as a hollow's shell is."""
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props, INTEGRATION, False)
    return float(props.Mass())


def corner_in(solid: Any, shape: Any) -> bool:
    """Whether any corner of a shape is inside a solid."""
    classifier = BRepClass3d_SolidClassifier(solid)
    for vertex in vertices(shape):
        classifier.Perform(BRep_Tool.Pnt_s(TopoDS.Vertex(vertex)), _ON)
        if classifier.State() == TopAbs_IN:
            return True
    return False


def nested(solid: Any) -> tuple[Any, float, int, int]:
    """A solid's outer shell and what it goes round; how many hollows it has, and how many of its shells lie otherwise
    than they say."""
    outer = BRepClass3d.OuterShell_s(TopoDS.Solid(solid))
    hull = BRepBuilderAPI_MakeSolid(outer).Solid()
    enclosed = signed_volume(hull)
    others = [shell for shell in shells(solid) if not shell.IsSame(outer)]
    wrong = int(enclosed <= 0.0)
    wrong += sum(signed_volume(shell) >= 0.0 or not corner_in(hull, shell) for shell in others)
    return outer, enclosed, len(others), wrong


def only_misread(shape: Any) -> bool:
    """Whether all OpenCascade has against a shape is where a hollow of it lies, and it does lie inside: every shell of
    it sound, each of its solids' as they say, no hollow in another."""
    found = solids(shape)
    if not any(len(shells(solid)) > 1 for solid in found) or not all(BRepCheck_Analyzer(s).IsValid() for s in shells(shape)):
        return False
    for solid in found:
        outer, _, count, wrong = nested(solid)
        if wrong:
            return False
        if count > 1:
            hollows = [BRepBuilderAPI_MakeSolid(TopoDS.Shell(shell.Reversed())).Solid()
                       for shell in shells(solid) if not shell.IsSame(outer)]  # fmt: skip
            if any(corner_in(a, b) for a in hollows for b in hollows if a is not b):
                return False
    return True

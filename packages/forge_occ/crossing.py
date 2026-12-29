"""Whether the faces OpenCascade rounds edges with run through each other.

Where the rounds of a cut's rim on a curved face meet at its corner,
OpenCascade fills what is between them with a patch of its own. Now and then
it runs through a round beside it, or folds through itself, tenths of a
millimetre deep, and OpenCascade's own check of the solid finds nothing wrong
in it: a slot's rim on a ball, rounded (a fuzz's: docs/V2-stage4b-0c.md 3.5,
revision 28, step 4's eighty-first part). No mesh of such a part is sound
however fine, so no file could be made of it; nor is its skin a part's.

So such a patch and the faces round it are meshed on their own, coarsely
first: a mesh none of whose triangles meet but where they are joined shows it
is sound. One that isn't may only be too coarse: made otherwise, then finer,
as the part's own mesh would be (:func:`~forge_occ.export.mesh_part`), and only
where none is does the patch run through them.
"""

from __future__ import annotations

from typing import Any

from OCP.BRep import BRep_Builder
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.collections import (
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as IndexedMap,
)
from OCP.GeomAbs import GeomAbs_BSplineSurface
from OCP.TopoDS import TopoDS, TopoDS_Compound

from .occt import faces, vertices

__all__ = ["DEFLECTION", "fitted_faces", "patches_cross"]

#: How closely the patches are meshed first (mm): as a part's file is.
DEFLECTION = 0.01
#: The meshes tried in turn: how much finer, and OpenCascade's mesher's two ways (points inside a face where its surface
#: asks for them or not, and how far a chord may turn, in radians).
_TRIED = tuple((scale, *manner) for scale in (1.0, 0.25, 0.0625)
               for manner in ((False, 0.5), (False, 0.1), (True, 0.1)) if scale > 0.1 or manner == (False, 0.5))  # fmt: skip


#: The most triangles a finer mesh is made of (about four times as many as one four times coarser): a part's file is no
#: finer than that. (The rounds of a ball's joint 7 mm across, which every coarser mesh crossed: 607,670 triangles, 50 s
#: and 3.8 GB, a runner's worker dead of it.)
_MOST = 300_000


def fitted_faces(before: Any, made: Any) -> list[Any]:
    """The faces of ``made``'s that ``before`` hasn't whose surface is fitted, a B-spline."""
    old = IndexedMap()
    for face in faces(before):
        old.Add(face)
    return [f for f in faces(made) if old.FindIndex(f) < 1
            and BRepAdaptor_Surface(TopoDS.Face(f), False).GetType() == GeomAbs_BSplineSurface]  # fmt: skip


def patches_cross(fitted: list[Any], made: Any) -> bool:
    """Whether one of ``made``'s ``fitted`` faces, or one beside it, runs through another or itself."""
    from forge_checks.mesh import MeshView

    from .export import _triangulate

    if not fitted:
        return False
    corners = IndexedMap()
    for face in fitted:
        for vertex in vertices(face):
            corners.Add(vertex)
    around = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(around)
    for face in faces(made):
        if any(corners.FindIndex(v) >= 1 for v in vertices(face)):
            builder.Add(around, face)
    counts: dict[float, int] = {}
    for scale, controlled, angular in _TRIED:
        if any(count * coarser / scale > _MOST for coarser, count in counts.items()):
            break
        mesh, _, _ = _triangulate(around, DEFLECTION * scale, angular, controlled)
        counts[scale] = min(len(mesh.faces), counts.get(scale, len(mesh.faces)))
        if not MeshView(mesh, source="mesh-file", deflection=0.0).crosses_itself():
            return False
    return True

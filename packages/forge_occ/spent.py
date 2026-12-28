"""Whether a cut refused for removing nothing has nothing to remove: what it would take, taken already.

The solver places every cut into its host's material, and a build refuses a
cut that removes nothing of the part made so far
(:func:`~forge_occ.planned._cuts_removed`): OpenCascade misread the step, or
the cuts made before it took all it would. The spec's checks ask about a cut
that lies in another where they know the two outlines (a hole within a
pocket on one face); a hexagon through everything within a wider one, cut
from the other end, or a blind hole slanting into a wider one through a
ball, got past them (a fuzz's: V2-stage4b-0c.md 3.5, revision 28, step 4's
seventy-eighth part). Then every way to make it removes nothing, and it is
the spec's: a CAN'T that says which cuts took it.

Told on the exact part: every point tried within the cut's tool, on a grid
as fine as the tool is narrow, is out of the part made so far, and each is
within the tool of a cut made before it, or out of every body.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Trsf
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_IN

from .backend import OccBackend
from .errors import OccError
from .occt import solids
from .view import _box_of

__all__ = ["Spent", "nothing_to_cut"]

#: Points along the longest and the shortest side of a tool's box that it is tried at.
_MOST, _FEWEST = 41, 9
#: Fewer points than this found within a tool say nothing.
_ENOUGH = 60


@dataclass(frozen=True)
class Spent:
    """A cut with nothing left to take: the item, and the cuts that took it."""

    item: str
    by: tuple[str, ...]

    def message(self) -> str:
        """The CAN'T, in the person's terms."""
        whom = "nothing is there" if not self.by else (
            f"{self.by[0] if len(self.by) == 1 else ', '.join(self.by[:-1]) + ' and ' + self.by[-1]} "
            f"{'has' if len(self.by) == 1 else 'have'} taken all of it already")  # fmt: skip
        return f"{self.item} would cut nothing: where it is cut, {whom}"


def nothing_to_cut(planned: Any, built: Any, *, backend: Any = None) -> Spent | None:
    """Why a refused cut has nothing to take (see the module): ``planned`` the plan, ``built`` what building it came to
    (with a gap); None where every way it was refused isn't for removing nothing, or something is there."""
    gap = built.gap
    if gap is None:
        return None
    mine = [r for r in built.refusals if r.item in {p.key for p in planned.items if p.item == gap.item}]
    if not mine or not all("removed nothing" in str(r.error.get("message", "")) for r in mine):
        return None
    written = planned.written(built.choice)
    products: dict[str, Any] = {}
    with contextlib.suppress(OccError):
        (backend or OccBackend()).build(written.document, "part", kept=products)
    steps = {s.id: s for s in written.document.steps("part")}
    cut = next((s for s in written.chain.parts if s == mine[-1].step), None)
    if cut is None or cut not in steps or not all(i in products for i in steps[cut].inputs):
        return None
    part, *tools = (products[i].shape for i in steps[cut].inputs)
    points = [p for tool in tools for p in _within(tool)]
    if len(points) < _ENOUGH or any(_inside(part, p) for p in points):
        return None
    by: list[str] = []
    for step in written.chain.parts:
        if step == cut:
            break
        if step not in steps or steps[step].op != "subtract" or step not in written.owners:
            continue
        others = [products[i].shape for i in steps[step].inputs[1:] if i in products]
        if any(_inside(other, p) for other in others for p in points):
            by.append(planned.planned(written.owners[step]).item)
    return Spent(gap.item, tuple(dict.fromkeys(by)))


def _within(tool: Any) -> list[tuple[float, float, float]]:
    """Points within a tool, on a grid across its box along its own principal axes: a slanting hole 0.07 mm across and 17
    long is hardly met by one along the part's."""
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(tool, props)
    own = props.PrincipalProperties()
    first, third = own.FirstAxisOfInertia(), own.ThirdAxisOfInertia()
    there = gp_Trsf()
    there.SetTransformation(gp_Ax3(props.CentreOfMass(), gp_Dir(first), gp_Dir(third)))
    back = there.Inverted()
    seen = _grid_within(BRepBuilderAPI_Transform(tool, there, True).Shape())
    found = []
    for p in seen:
        q = gp_Pnt(*p).Transformed(back)
        found.append((q.X(), q.Y(), q.Z()))
    return found


def _grid_within(tool: Any) -> list[tuple[float, float, float]]:
    """Points within a solid, on a grid across its box."""
    box = _box_of(tool, held=False)
    lo, hi = np.asarray(box.lo), np.asarray(box.hi)
    size = hi - lo
    step = max(float(size.max()) / (_MOST - 1), float(size.min()) / (_FEWEST - 1), 1e-6)
    counts = [max(math.ceil(float(s) / step), 2) for s in size]
    axes = [lo[k] + size[k] * (np.arange(counts[k]) + 0.5) / counts[k] for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    found: list[tuple[float, float, float]] = []
    for solid in solids(tool):
        classifier = BRepClass3d_SolidClassifier(solid)
        for p in grid:
            classifier.Perform(gp_Pnt(float(p[0]), float(p[1]), float(p[2])), 1e-7)
            if classifier.State() == TopAbs_IN:
                found.append((float(p[0]), float(p[1]), float(p[2])))
    return found


def _inside(shape: Any, p: tuple[float, float, float]) -> bool:
    for solid in solids(shape):
        classifier = BRepClass3d_SolidClassifier(solid, gp_Pnt(*p), 1e-7)
        if classifier.State() == TopAbs_IN:
            return True
    return False

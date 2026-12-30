"""The STEP file of a part: written, read back by OpenCascade and held to the part, then judged as Forge's own reader reads
it (docs/V2-stage4b-0d1.md, 10).

OpenCascade writes the file. Read back by OpenCascade it must be the part
again: the same solids, sound, as large each way, of as many faces of each
kind (:func:`~forge_occ.export.check_step`). That tells what a program built
on OpenCascade makes of it, and nothing of what its writer and its reader both
have wrong. So the judge judges the file's text, read by Forge's own code
(:mod:`forge_checks.stepview`): every place of its faces on the spec's
surface, and every place of the spec's on its faces, both ways, its volume,
the checks and the fresh probes. And the two readings are held together: the
edges OpenCascade has made of the file lie on the surface Forge's reader has.

A file that writes something Forge's reader doesn't read
(:class:`~forge_checks.part21.StepUnreadError`) is judged as OpenCascade
reads it, and the record says so; one it finds wrong is held.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["StepJudged", "judged_step"]

#: How far along each edge of OpenCascade's reading it is held to Forge's: shares of its length by its parameter.
_ALONG = (0.0, 0.25, 0.5, 0.75)


@dataclass(frozen=True)
class StepJudged:
    """The file, what judging it found (a :class:`~forge_checks.judge.ViewJudgement`), and what reading it back did."""

    data: bytes
    found: Any
    read_back: dict[str, Any]


def judged_step(shape: Any, stem: str, judge: Any, seed: int, name: str) -> StepJudged:
    """The part's STEP file, judged under ``name``; raises :class:`~forge_occ.errors.OperationError` where it isn't the
    part read back, or isn't a STEP file as Forge's reader reads one."""
    from forge_checks.part21 import StepTextError, StepUnreadError
    from forge_checks.stepview import open_step
    from forge_checks.view import ViewProxy
    from forge_occ.errors import OperationError
    from forge_occ.export import StepPart, check_step, write_step
    from forge_occ.view import BrepView

    parts = [StepPart(stem, shape)]
    data = write_step(parts)
    back, report = check_step(data, parts)
    said: dict[str, Any] = {"differences": report.parts[stem]}
    try:
        view = open_step(data, stem)
    except StepUnreadError as error:
        said["read_by"] = f"OpenCascade: Forge's own reader doesn't read it ({error})"
        found = judge.view(ViewProxy(BrepView(back.parts[stem], source="step-file")), name, seed)
        return StepJudged(data, found, said)
    except StepTextError as error:
        raise OperationError(f"Forge's own reader finds the STEP file wrong: {error}", part=stem) from None
    said["read_by"] = "Forge's own reader"
    points, off = _edges_of(back.parts[stem])
    apart = ~view.near(points, off + view.solid.uncertainty + 1e-6)
    if apart.any():
        at = points[int(np.argmax(apart))]
        raise OperationError("OpenCascade reads the STEP file otherwise than Forge's own reader does", part=stem,
                             places=int(apart.sum()), of=len(points), first=[float(x) for x in at])  # fmt: skip
    return StepJudged(data, judge.view(ViewProxy(view), name, seed), said)


def _edges_of(shape: Any) -> tuple[Any, Any]:
    """Places along every edge of a part, and how far off each edge is held."""
    from forge_occ.occt import boundary, edges
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopoDS import TopoDS

    points, off = [], []
    with boundary("reading a STEP part's edges"):
        for each in edges(shape):
            edge = TopoDS.Edge(each)
            if BRep_Tool.Degenerated_s(edge):
                continue
            curve, held = BRepAdaptor_Curve(edge), BRep_Tool.Tolerance_s(edge)
            first, last = curve.FirstParameter(), curve.LastParameter()
            for share in _ALONG:
                p = curve.Value(first + share * (last - first))
                points.append((p.X(), p.Y(), p.Z()))
                off.append(held)
    return np.array(points, dtype=np.float64).reshape(-1, 3), np.array(off, dtype=np.float64)

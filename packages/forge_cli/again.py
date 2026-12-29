"""A part built, and held by its judge or not carried by STEP, built again other ways (docs/V2-stage4.md, 8).

OpenCascade can misread a step silently: a valid solid that isn't the
spec's. Its judge finds that; and, each item's constructions being proven
to make the same part (section 5), another of them may be read right. So a
part held on its exact model is built again with one item at a time made
another way (:func:`~forge_occ.planned.other_builds`), what the judge found
wrong first, and the first the judge passes, on everything it asks, is the
part. Where none is, the first build's findings stand, and the part is held.
The judge is the same, and asks the same: nothing it held is passed.

So too a part the judge passes and a STEP file of it doesn't hold (read
back, OpenCascade makes another part of it: a ball's face whose seam and
poles lie where another body cuts it): the same part with its faces parted
elsewhere may be. Asked of the exact model alone, before any file is
written.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

__all__ = ["judged_again", "suspects"]


def judged_again(planned: Any, built: Any, judge: Any, found: Any, seed: int, *,
                 carried: bool = True) -> tuple[Any, Any, int]:  # fmt: skip
    """A part built and judged (``found``, on its exact model), and, where that held it, or (``carried``) STEP doesn't
    hold it, built again other ways: the first build the judge passes and STEP holds, what the judge found on it, and
    how many were built; else the build and findings given (one the judge passes and no STEP file holds, too), and the
    ways that left the part in pieces (:attr:`~forge_occ.planned.PlannedBuild.parted`)."""
    from forge_checks.view import ViewProxy
    from forge_occ.export import step_holds
    from forge_occ.planned import other_builds
    from forge_occ.view import BrepView

    if found.passed and (not carried or step_holds(built.result.shape)):
        return built, found, 0
    first = _seamed(planned) if found.passed else suspects(planned, built, found)
    tried = 0
    parted: list[Any] = []
    for other in other_builds(planned, built, first, parted=parted):
        assert other.result is not None  # those refused are passed over
        tried += 1
        if carried and not step_holds(other.result.shape):
            continue
        again = judge.view(ViewProxy(BrepView(other.result.shape)), found.name, seed)
        if again.passed:
            return other, again, tried
    return replace(built, parted=tuple(parted)), found, tried


def suspects(planned: Any, built: Any, held: Any) -> list[str]:
    """The items of a part held that its judge's findings point at: those whose checks or fresh probes it held, then
    those whose tools' boxes hold a point of the surface it missed, the smallest box first, then those whose are by one,
    the nearest first (a fuzz's posts' upright edges bevelled down to a face engraved beside them, the bevel's end
    wrong 0.03 mm in from that face)."""
    found = [f.item for f in held.held if f.item is not None]
    boxes = [
        (planned.planned(key).item, box)
        for key, mine in planned.written(built.choice).chain.boxes.items()
        for box in mine
    ]
    beside: list[tuple[float, float, str]] = []
    for miss in held.accounting.misses:
        off = [(max(max(box.lo[k] - miss.point[k], miss.point[k] - box.hi[k]) for k in range(3)), _size(box), item)
               for item, box in boxes]  # fmt: skip
        found += [item for _, _, item in sorted((0.0, size, item) for away, size, item in off if away <= 1e-6)]
        beside += [each for each in off if 1e-6 < each[0] <= _BY]
    return list(dict.fromkeys([*found, *(item for _, _, item in sorted(beside))]))


#: How far a tool's box may be from a point of the surface missed to be by it (mm).
_BY = 1.0


def _seamed(planned: Any) -> list[str]:
    """The items of a part STEP doesn't hold that may be made with their faces parted elsewhere: a round body's seam, a
    ball's poles (V2-stage4.md, 5.8), the first body first. Made another way, a cut of it moves neither: a fuzz's ball
    with five cuts had its eight builds spent on them, and two of its own five ways are held."""
    return [p.item for p in planned.items if any("5.8" in way.proof.split(", ") for way in p.constructions)]


def _size(box: Any) -> float:
    return float((box.hi[0] - box.lo[0]) * (box.hi[1] - box.lo[1]) * (box.hi[2] - box.lo[2]))

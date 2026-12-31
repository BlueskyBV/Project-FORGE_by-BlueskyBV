"""Helpers the ``plan`` role's kinds and program share (a leaf: it imports neither the kinds' modules nor the program), moved at stage 4b.0b's step 3."""

from __future__ import annotations

import math
from collections.abc import Mapping

from forge_spec.draft import Faces, Item
from forge_spec.placement import Instance
from forge_spec.values import Value

from forge_plan.errors import GapError, PlanError
from forge_plan.items.plan._edges import Queries
from forge_plan.write import Box, Chain, Done, RoundingOp, Vec, axis_of, length


class HollowGapError(GapError):
    """A hollow no construction is written for: where two walls of different thickness meet at a rounded edge."""


def _mm(item: Item, name: str) -> float:
    value = item.get(name)
    if not isinstance(value, Value):
        raise PlanError(f"its {name} is no size", item=item.id)
    return value.made_in("mm")


def _open(shell: Item) -> set[str]:
    opened = shell.get("open")
    return set(opened.faces) if isinstance(opened, Faces) else set()


def _walls(shell: Item, opposites: Mapping[str, str]) -> dict[str, float]:
    """Each face's wall: none where open, the floor opposite an open face, else the thickness."""
    t = _mm(shell, "thickness")
    floor = shell.get("floor")
    f = floor.made_in("mm") if isinstance(floor, Value) else t
    opened = _open(shell)
    return {
        d: 0.0 if d in opened else (f if opposites[d] in opened else t)
        for d in opposites
    }


def foot_behind(copy: Instance, near: float) -> float:
    """How far a leaning body's hollow, open at its foot, is made behind where the solver has it start (``near``, clear
    of the face the body leans on): on past that face all across."""
    foot = copy.local or copy
    return 2.0 * abs(near - foot.origin["xyz".index(axis_of(foot.normal))]) + 1.0


def leaned_to_its_face(chain: Chain, shell: Item, body: Item, copy: Instance, tool: str, step: str, lo: Vec, hi: Vec) -> str:
    """A leaning body's hollow that is open at its foot (shell.md): made upright from behind the face the body leans on
    (:func:`foot_behind`), leaned with it, and kept on that face's open side, so that it runs right to the face; then
    moved with what the body leans on, where that is turned or leaning itself."""
    from forge_plan.moved import transform_params

    motion, foot = chain.motions[(body.id, copy.index)][2], copy.local or copy
    lean = motion if copy.frame is None or copy.local is None else copy.frame.inverse().after(motion)
    leaned = chain.step(f"{step}.leaned", "transform", transform_params(lean), item=shell.id, inputs=(tool,))
    k = "xyz".index(axis_of(foot.normal))
    low, high = (list(end) for end in lean.box(lo, hi))
    for j in range(3):
        low[j], high[j] = low[j] - 1.0, high[j] + 1.0
    (low if foot.normal[k] > 0.0 else high)[k] = foot.origin[k]
    kept = (low[0], low[1], low[2]), (high[0], high[1], high[2])
    keep = chain.box(f"{step}.keep", *kept, item=shell.id)
    made = chain.boolean(f"{step}.open", "intersect", [leaned, keep], item=shell.id)
    if copy.frame is not None and copy.local is not None:
        made = chain.step(f"{step}.moved", "transform", transform_params(copy.frame), item=shell.id, inputs=(made,))
        kept = copy.frame.box(*kept)
    chain.cut_box(Box(*kept, shell.id, copy.index))
    return made


def _inner(earlier: Done, t: float) -> float:
    """What a rounding of an edge between two walls ``t`` thick leaves on the hollow's edge under it."""
    return earlier.size - (2 - math.sqrt(2)) * t if earlier.bevel else earlier.size - t


def _span(
    centre: Vec, u: Vec, low: float, high: float, halves: Mapping[str, float]
) -> tuple[Vec, Vec]:
    up = axis_of(u)
    lo, hi = list(centre), list(centre)
    for axis, half in halves.items():
        k = "xyz".index(axis)
        lo[k], hi[k] = centre[k] - half, centre[k] + half
    k = "xyz".index(up)
    a, b = centre[k] + u[k] * low, centre[k] + u[k] * high
    lo[k], hi[k] = min(a, b), max(a, b)
    return (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])


def _round(chain: Chain, shell: Item, copy: Instance, tool: str, earlier: Done, size: float,
           queries: Queries, n: int) -> str:  # fmt: skip
    op, name = (
        (RoundingOp.CHAMFER, "distance")
        if earlier.bevel
        else (RoundingOp.FILLET, "radius")
    )
    step = chain.step(f"{shell.id}.{copy.index}.inner_{n}", op,
                      {name: length(size), "edges": {"queries": queries.found, "at_least": 1}},
                      item=shell.id, inputs=(tool,))  # fmt: skip
    return step


def _check_walls(shell: Item, pair: frozenset[str], walls: Mapping[str, float]) -> bool:
    """Whether the hollow follows a rounding of this edge: both its faces walls, of one thickness."""
    faces = sorted(pair)
    thick = [walls.get(f) for f in faces]
    if any(w is None for w in thick):
        return False
    if any(w == 0.0 for w in thick):
        return False  # a rim, rounded after the hollow
    if thick[0] != thick[1]:
        raise HollowGapError(f"its {faces[0]}-{faces[1]} edge is rounded where walls of different thickness meet "
                        "(shell.md: the hollow there is what the walls' distances leave)", item=shell.id)  # fmt: skip
    return True

"""What the check compiler holds for a slot: its entry in the ``compile`` registry (its branches moved from ``compiler.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from forge_spec.draft import Item

from forge_checks.items.compile._common import (
    _STRAIGHT,
    IN_ITS_RIM,
    PAST_RIM,
    _mm,
    _t,
    _v,
    side_end,
)
from forge_checks.items.compile.protocol import CompileKind
from forge_checks.kinds.position import Centre, Middle, Position, RoundEdge
from forge_checks.kinds.size import Between
from forge_checks.kinds.surfaces import Plane, Round
from forge_checks.place import Copy, RoundSide

if TYPE_CHECKING:
    from forge_checks.items.compile._context import CompileContext
    from forge_checks.kinds.position import Ref


class Slot(CompileKind):
    key = "slot"

    def checks(self, c: CompileContext, item: Item) -> None:
        width, length = _mm(item.get("width")), _mm(item.get("length"))
        assert c._choice_value(item, "along") is not None, "a slot runs along an axis"
        round_ends = c._choice_value(item, "ends") == "round"
        c.size(item, width / 2)
        for copy in c.copies(item):
            assert copy.span is not None
            along = c._choice_for(item, "along", copy)  # on each copy's face (copies facing different ways)
            assert along is not None
            if _runs_round(c, item, copy):  # round a side, running round it: as a rectangular pocket there is
                from forge_checks.items.compile.pocket import _round_checks

                _round_checks(c, item, copy)
                continue
            a, n = _v(c.along(copy, along)), _v(copy.direction)
            if copy.axes is None:  # a keyway round a side (slot.md, "Round a side"): across it round the side
                across_axis = ""
                across = _keyway_ways(c, item, copy)[1]
            else:
                across_axis = copy.axes[1] if along == copy.axes[0] else copy.axes[0]
                across = _v(c.along(copy, across_axis))
            depth = copy.span[1]
            zone = _zone(c, item, copy)  # past its rim's rounding's zone round a side (c.rim_zone)
            if zone is None:
                c.unfitted(item, "width", IN_ITS_RIM)
                c.unfitted(item, "length", IN_ITS_RIM)
                c._cut_depth(item, copy, width / 2, width / 2, depth, (along, length / 2, width / 2))
                continue
            straight = (length - width) / 2 if round_ends else length / 2
            circle = c._round_ends(item, copy, across_axis)
            breadth: Between | Position
            if circle is None:
                walls = [
                    c.cut_wall(copy, s * across, width / 2, a, straight, zone)
                    for s in (1, -1)
                ]
                breadth = Between(walls[0], walls[1], _t(across))
            else:
                # About as long as it is wide, a round-ended slot's sides are all arc.
                breadth = Position(
                    _t(across), RoundEdge(circle[0], -1), RoundEdge(circle[1], 1)
                )
            c.check(item, "width", "size", width, c.tol(item.get("width")), breadth, copy.index)  # fmt: skip
            if round_ends:
                ends = [Round(_t(_v(copy.point) + s * (length - width) / 2 * a), _t(-n), width / 2, zone,
                              side_end(copy, zone), True) for s in (-1, 1)]  # fmt: skip
                span = Position(_t(a), RoundEdge(ends[0], -1), RoundEdge(ends[1], 1))
                c.check(
                    item,
                    "length",
                    "size",
                    length,
                    c.tol(item.get("length")),
                    span,
                    copy.index,
                )
            else:
                ends_planes = [
                    c.cut_wall(copy, s * a, length / 2, across, width / 2, zone)
                    for s in (1, -1)
                ]
                c.check(item, "length", "size", length, c.tol(item.get("length")),
                           Between(ends_planes[0], ends_planes[1], _t(a)), copy.index)  # fmt: skip
            c._cut_depth(
                item, copy, width / 2, width / 2, depth, (along, length / 2, width / 2)
            )
        c._choice(item, "along")
        c._choice(item, "ends")
        c._cut_fields(item)

    def sides(
        self, c: CompileContext, item: Item, copy: Copy, axis: str
    ) -> tuple[Plane, Plane] | None:
        if _runs_round(c, item, copy):  # running round a side: its walls square to the side's axis
            from forge_checks.items.compile.pocket import _round_sides

            return _round_sides(c, item, copy, axis)
        if copy.span is not None and copy.axes is None:  # a keyway: its square ends along the side's axis
            if axis != c._choice_for(item, "along", copy) or c._choice_value(item, "ends") == "round":
                return None
            a, across = _keyway_ways(c, item, copy)
            half, other = _mm(item.get("length")) / 2, _mm(item.get("width")) / 2
            zone = _zone(c, item, copy)
            if zone is None:
                return None
            return c.cut_wall(copy, a, half, across, other, zone), c.cut_wall(copy, -a, half, across, other, zone)
        if copy.span is None or copy.axes is None:
            return None
        if c._round_ends(item, copy, axis) is not None:
            return None
        a = _v(c.along(copy, axis))
        across = _v(
            c.along(copy, (copy.axes[1] if axis == copy.axes[0] else copy.axes[0]))
        )
        along = c._choice_for(item, "along", copy)
        half = _mm(item.get("length" if axis == along else "width")) / 2
        other = _mm(item.get("width" if axis == along else "length")) / 2
        if axis != along and c._choice_value(item, "ends") == "round":
            other -= _mm(item.get("width")) / 2
        return (
            c.cut_wall(copy, a, half, across, other),
            c.cut_wall(copy, -a, half, across, other),
        )

    def round_ends(
        self, c: CompileContext, item: Item, copy: Copy, axis: str
    ) -> tuple[Round, Round] | None:
        """A round-ended slot's ends, along it; across it too, when it is about as long as it is wide."""
        if copy.span is None:
            return None
        if _runs_round(c, item, copy):  # running round a side: its ends round it
            from forge_checks.items.compile.pocket import _round_ends

            return _round_ends(c, item, copy, axis)
        n = _v(copy.direction)
        if c._choice_value(item, "ends") != "round":
            return None
        along = c._choice_for(item, "along", copy)
        width, length = _mm(item.get("width")), _mm(item.get("length"))
        if axis != along and length - width >= _STRAIGHT:
            return None
        ahead = _v(c.along(copy, str(along)))
        zone = _zone(c, item, copy)
        if zone is None:
            return None
        ends = [Round(_t(_v(copy.point) + s * (length - width) / 2 * ahead), _t(-n), width / 2, zone,
                      side_end(copy, zone), True) for s in (-1, 1)]  # fmt: skip
        return ends[0], ends[1]


    # A keyway round a side (slot.md, "Round a side"): its copies have no frame axes round the side, only along it.
    def centre_ref(self, c: CompileContext, item: Item, copy: Copy, axis: str) -> Ref | None:
        if _runs_round(c, item, copy):  # running round a side: along its axis, between its walls facing along it
            walls = self.sides(c, item, copy, axis)
            return Middle(*walls) if walls is not None else None
        if copy.axes is not None or axis != c._choice_for(item, "along", copy):
            return super().centre_ref(c, item, copy, axis)
        ends = self.round_ends(c, item, copy, axis)
        if ends is not None:
            return Middle(Centre(ends[0]), Centre(ends[1]))
        walls = self.sides(c, item, copy, axis)
        return Middle(*walls) if walls is not None else None

    def edge_ref(self, c: CompileContext, item: Item, copy: Copy, axis: str, sign: float) -> Ref | None:
        if _runs_round(c, item, copy):  # running round a side: along its axis, its wall facing that way
            walls = self.sides(c, item, copy, axis)
            return None if walls is None else walls[0] if sign > 0 else walls[1]
        if copy.axes is not None or axis != c._choice_for(item, "along", copy):
            return super().edge_ref(c, item, copy, axis, sign)
        ends = self.round_ends(c, item, copy, axis)
        if ends is not None:
            return RoundEdge(ends[1] if sign > 0 else ends[0], -1.0)
        walls = self.sides(c, item, copy, axis)
        return None if walls is None else walls[0] if sign > 0 else walls[1]

    def own_surface(self, c: CompileContext, item: Item, copy: Copy) -> Round | Plane | None:
        if _runs_round(c, item, copy):  # its wall facing along the side's axis
            from forge_checks.items.compile.pocket import _round_sides

            assert copy.host is not None
            side = c.placed.face(copy.host)
            walls = _round_sides(c, item, copy, getattr(side, "axis", ""))
            return None if walls is None else walls[0]
        return _keyway_wall(c, item, copy) if copy.axes is None and copy.span is not None else None

    def round_copy(self, c: CompileContext, item: Item, copy: Copy, side: RoundSide
                   ) -> tuple[Round | Middle, float, float] | None:  # fmt: skip
        """Its angle round the side as the middle of its two walls; its width; their middle's distance from the axis.
        Running round the side, the middle of its ends round it."""
        if copy.axes is not None or copy.span is None:
            return super().round_copy(c, item, copy, side)
        if _runs_round(c, item, copy):
            from forge_checks.items.compile.pocket import ENTRY as POCKET

            return POCKET.round_copy(c, item, copy, side)
        a, across = _keyway_ways(c, item, copy)
        width, length = _mm(item.get("width")), _mm(item.get("length"))
        straight = (length - width) / 2 if c._choice_value(item, "ends") == "round" else length / 2
        # Past the side's axis its walls are seen on the near side only, from the mouth to the axis: a slot right
        # through a rod has walls whose middle runs through the axis, which shows no turn about it as a whole
        # (generated part 7270: its angle measured from 0.76 mm out, ±1.04 degrees on its files, and blind to a turn).
        near = min(copy.span[1], side.radius)
        zone = _zone(c, item, copy)
        if zone is None or zone > near - PAST_RIM:
            return None
        walls = (_near_wall(c, copy, across, width / 2, a, straight, near, zone),
                 _near_wall(c, copy, -across, width / 2, a, straight, near, zone))  # fmt: skip
        if not all(c.seen(w) for w in walls):
            return None
        return Middle(*walls), width, max((side.radius - near / 2 if side.outward else side.radius + near / 2), width / 2)


def _runs_round(c: CompileContext, item: Item, copy: Copy) -> bool:
    """A slot round a side running round it, along an axis square to the side's (slot.md, "Round a side")."""
    if copy.axes is not None or copy.span is None or copy.host is None:
        return False
    side = c.placed.face(copy.host)
    return isinstance(side, RoundSide) and c._choice_for(item, "along", copy) != side.axis


def _near_wall(c: CompileContext, copy: Copy, way: np.ndarray, at: float, across: np.ndarray, half: float,
               depth: float, start: float = 0.0) -> Plane:  # fmt: skip
    """A cut's wall round a side (:meth:`CompileContext.cut_wall`), from ``start`` in from its mouth (past its rim's
    rounding's zone) only ``depth`` in."""
    assert copy.span is not None
    if depth >= copy.span[1]:
        return c.cut_wall(copy, way, at, across, half, start)
    centre = _v(copy.point) - (start + depth) / 2 * _v(copy.direction) + at * way
    return Plane(_t(centre), _t(-way), first=_t(across), half=(half, (depth - start) / 2))


def _zone(c: CompileContext, item: Item, copy: Copy) -> float | None:
    """How far in from its mouth a slot's walls are measured from: past its rim's rounding's zone round a side
    (:meth:`CompileContext.rim_zone`), 0 elsewhere; None where too little of them lies past it (:data:`PAST_RIM`)."""
    assert copy.span is not None
    zone = c.rim_zone(item, copy, _mm(item.get("width")) / 2)
    if zone > 0.0 and zone > copy.span[1] - PAST_RIM:
        return None
    return zone


def _keyway_wall(c: CompileContext, item: Item, copy: Copy) -> Plane | None:
    """A keyway's wall on its + side round the side; None where it lies within its rim's rounding's zone."""
    a, across = _keyway_ways(c, item, copy)
    width, length = _mm(item.get("width")), _mm(item.get("length"))
    straight = (length - width) / 2 if c._choice_value(item, "ends") == "round" else length / 2
    zone = _zone(c, item, copy)
    return None if zone is None else c.cut_wall(copy, across, width / 2, a, straight, zone)


def _keyway_ways(c: CompileContext, item: Item, copy: Copy) -> tuple[np.ndarray, np.ndarray]:
    """A keyway's way along the side's axis, and its way across, round the side, square to that and its way out."""
    a = _v(c.along(copy, str(c._choice_for(item, "along", copy))))
    return a, np.cross(a, _v(copy.direction))


ENTRY = Slot()

"""What the oracle makes for a tab: its entry in the ``oracle`` registry (its branches moved from ``oracle.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from forge_numeric import vector as fv
from forge_spec.draft import Item

from forge_checks import rounds
from forge_checks.csg import Inter, Node
from forge_checks.items.oracle._shapes import (
    _axis,
    _choice,
    _frame,
    _mm,
    _on_side,
    _prism_of,
    _vec,
    box_chains,
    cone_seen_upright,
    copy_axes,
    standing_box,
)
from forge_checks.items.oracle.protocol import OracleKind
from forge_checks.place import (
    Copy,
    Face,
    FlatFace,
    Hollow,
    Placed,
    RoundBall,
    RoundCone,
    RoundSide,
    in_axes,
)
from forge_checks.shapes import Ball, Complement, Prism, RoundRect

if TYPE_CHECKING:
    from forge_checks.oracle import _Making


class Tab(OracleKind):
    key = "tab"

    def node(
        self, item: Item, copy: Copy, face: Face | None, placed: Placed
    ) -> Node:
        if _choice(item, "end") == "round":
            return _round_end_tab(copy, item, face)
        assert copy.axes is not None
        a1, a2 = copy.axes
        thin = in_axes(_choice(item, "thickness_along") or a2, copy.axes)
        sizes = {
            thin: _mm(item.get("thickness")),
            (a2 if thin == a1 else a1): _mm(item.get("width")),
        }
        return standing_box(copy, sizes[a1], sizes[a2], _mm(item.get("length")), face)

    def rim_chains(self, target: Item, copy: Copy, which: str, pairs: tuple[tuple[str, str], ...], making: _Making,
                   whole: Node, hollow: Hollow | None) -> tuple[list[rounds.Chain], list[tuple[rounds.Chain, frozenset[str]]]]:  # fmt: skip
        if _choice(target, "end") != "round":
            return box_chains(target, copy, pairs, making, whole, hollow)
        return _round_tab_chains(_prism_of(whole)), []


def _round_end_tab(copy: Copy, item: Item, face: Face | None) -> Node:
    """A round-ended tab: its broad face's outline (two corners rounded), pushed across its thickness."""
    assert copy.axes is not None
    thin = _choice(item, "thickness_along")
    assert thin is not None
    thin = in_axes(thin, copy.axes)
    wide = next(a for a in copy.axes if a != thin)
    length, width, thickness = (
        _mm(item.get("length")),
        _mm(item.get("width")),
        _mm(item.get("thickness")),
    )
    u = np.asarray(copy.direction, dtype=float)
    bottom = -face.radius if isinstance(face, RoundSide) and face.outward else 0.0
    if isinstance(face, RoundBall):  # from the plane through its centre (revision 28, step 4's twenty-ninth part)
        bottom = -face.radius
    elif isinstance(face, RoundCone):  # from as deep as its foot goes
        bottom = -copy.foot
    span = length - bottom
    middle = np.asarray(copy.point) + u * (bottom + length) / 2
    r = width / 2
    # In the section, a runs across the tab (its width) and b out along it: the round end is at +b. Turned in its
    # face's plane, its width runs along its own turned axis (1b's first move).
    first, second = copy_axes(copy) if isinstance(face, FlatFace) else (_axis(copy.axes[0]), _axis(copy.axes[1]))
    frame = _frame(middle, first if wide == copy.axes[0] else second, u)
    section = RoundRect(width / 2, span / 2, (r, r, 0.0, 0.0))
    prism = Prism(frame, section, -thickness / 2, thickness / 2)
    if isinstance(face, RoundSide):
        return _on_side(prism, face)
    if isinstance(face, RoundBall):  # outside the ball, its foot following its curve
        return Inter((prism, Complement(Ball(face.centre, face.radius))))
    if isinstance(face, RoundCone):  # outside the cone as it sees it
        return Inter((prism, Complement(cone_seen_upright(face, copy))))
    return prism


def _round_tab_chains(prism: Prism) -> list[rounds.Chain]:
    """A round-ended tab's rim, by whichever name (tab.md, "Edges"): round each broad face, up one side's edge from its
    foot, round its half-circle, and down the other's, each running on smoothly into the next."""
    f = prism.frame
    shape = prism.shape
    assert isinstance(shape, RoundRect)
    h1, h2, r = shape.h1, shape.h2, shape.corners[0]
    straight = 2 * h2 - r  # up each side, from its foot
    first, second = rounds.Line2((1.0, 0.0)), rounds.Line2((0.0, 1.0))

    def risen(at: tuple[float, float, float], along: np.ndarray, side: np.ndarray, broad: np.ndarray) -> rounds.StraightEdge:
        """A side's edge along the way given, between the side and the broad face facing so."""
        u, v = (side, broad) if float(fv.dot(np.cross(side, broad), along)) > 0.0 else (broad, side)
        point = f.world(*(np.array([x]) for x in at))[0]
        return rounds.StraightEdge(_vec(point), _vec(along), straight, _vec(u), _vec(v), first, second)

    across, upward = np.asarray(f.u), np.asarray(f.v)
    found = []
    for c, sign in ((prism.t1, 1.0), (prism.t0, -1.0)):
        broad = sign * np.asarray(f.w)
        centre = f.world(np.array([0.0]), np.array([h2 - r]), np.array([c]))[0]
        edges: list[rounds.Edge] = [rounds.RoundEdge(_vec(centre), f.w, f.u, f.v, r, 0.0,
                                                    rounds.Line2((0.0, sign)), first, 0.0, math.pi)]  # fmt: skip
        if straight > 1e-9:
            edges = [risen((h1, -h2, c), upward, across, broad), *edges, risen((-h1, h2 - r, c), -upward, -across, broad)]
        found.append(rounds.Chain(tuple(edges), smooth=(True,) * (len(edges) - 1)))
    return found


ENTRY = Tab()

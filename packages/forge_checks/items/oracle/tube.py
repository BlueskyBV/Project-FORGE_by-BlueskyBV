"""What the oracle makes for a tube: its entry in the ``oracle`` registry (its branches moved from ``oracle.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
from forge_spec.draft import Item

from forge_checks import rounds
from forge_checks.csg import Minus, Node
from forge_checks.items.oracle._shapes import (
    _mm,
    _rim_chains,
    rod_node,
    round_footprint,
)
from forge_checks.items.oracle.protocol import OracleKind
from forge_checks.place import (
    Copy,
    Face,
    Hollow,
    Placed,
    RoundBall,
    RoundCone,
    RoundSide,
)
from forge_checks.shapes import Disc, Frame, Prism

if TYPE_CHECKING:
    from forge_checks.oracle import _Making


class Tube(OracleKind):
    key = "tube"

    def node(
        self, item: Item, copy: Copy, face: Face | None, placed: Placed
    ) -> Node:
        length = _mm(item.get("length"))
        if isinstance(face, (RoundSide, RoundBall, RoundCone)):
            # Round a side, on a ball or on a cone (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-second part):
            # its rod less its bore's, each from as deep as it is carried, outside what it stands on (its foot
            # following the curve; what it stands on shows in its bore).
            return Minus(rod_node(copy, face, _mm(item.get("outer_diameter")) / 2, length),
                         rod_node(copy, face, _mm(item.get("inner_diameter")) / 2, length))  # fmt: skip
        u = np.asarray(copy.direction, dtype=float)
        frame = Frame.along(copy.point, u)
        outer = Prism(frame, Disc(_mm(item.get("outer_diameter")) / 2), 0.0, length)
        return Minus(
            outer, Prism(frame, Disc(_mm(item.get("inner_diameter")) / 2), 0.0, length)
        )

    def rim_chains(self, target: Item, copy: Copy, which: str, pairs: tuple[tuple[str, str], ...], making: _Making,
                   whole: Node, hollow: Hollow | None) -> tuple[list[rounds.Chain], list[tuple[rounds.Chain, frozenset[str]]]]:  # fmt: skip
        return _rim_chains(
            target,
            copy,
            pairs,
            hollow,
            making.placed,
            _mm(target.get("outer_diameter")) / 2,
            _mm(target.get("outer_diameter")) / 2,
            _mm(target.get("length")),
        ), []

    def footprint_chain(self, item: Item, copy: Copy, corners: Mapping[frozenset[str], tuple[str, float]]) -> rounds.Chain:
        """The corner round its foot (edges.md, "joint"): round its outside, as a rod's (its bore isn't a side). It was
        a box's, round the box round it: a fuzz's tube on a block's face, its joint rounded 0.4 mm, was built with the
        round the definitions give and failed (V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-sixth part)."""
        return round_footprint(copy, _mm(item.get("outer_diameter")) / 2, rounds.Line2((-1.0, 0.0)))


ENTRY = Tube()

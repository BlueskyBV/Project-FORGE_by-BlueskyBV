"""What the two-draft comparison reads for an extrusion: its entry in the ``compare`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
extrusion's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from forge_spec.edge_names import corners_of
from forge_spec.items.compare.protocol import CompareKind

if TYPE_CHECKING:
    from forge_spec.draft import Item
    from forge_spec.items.compare._common import _Edge
    from forge_spec.placement import Instance


class Extrusion(CompareKind):
    key = "extrusion"

    def edges(self, item: Item, copy: Instance, which: str) -> Iterable[_Edge]:
        """Those listed by its outline's corners (schema 1.17), where they are; its sets', as a box's."""
        from forge_spec.items.compare._common import _INDEX, _add, _axis, _length
        from forge_spec.items.solve._common import _turn, degrees
        from forge_spec.placement import _turn_value
        from forge_spec.schema import FACE_AXES

        points = corners_of(which)
        if not points:
            yield from super().edges(item, copy, which)
            return
        k = max(range(3), key=lambda i: abs(copy.normal[i]))
        axes = copy.face_axes or FACE_AXES["+" + "xyz"[k]]
        e1, e2 = (_axis(_INDEX[a]) for a in axes)
        turn = _turn_value(item)
        c, s = (1.0, 0.0) if turn is None else _turn(degrees(turn))
        length = _length(item, "length") or 0.0
        for x, y in points:
            at = _add(_add(copy.origin, e1, c * x - s * y), e2, s * x + c * y)
            yield _add(at, copy.normal, length / 2), _axis(k), ("edge",), _axis(k, length)


ENTRY = Extrusion()

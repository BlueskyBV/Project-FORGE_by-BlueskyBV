"""What the oracle makes for a slot: its entry in the ``oracle`` registry (its branches moved from ``oracle.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from forge_spec.draft import Item

from forge_checks import rounds
from forge_checks.csg import Node
from forge_checks.items.oracle._shapes import (
    _choice,
    _mm,
    flat_cut_chains,
    flat_cut_node,
    round_side_prism,
)
from forge_checks.items.oracle.protocol import OracleKind
from forge_checks.place import (
    Copy,
    Face,
    Placed,
    RoundBall,
    RoundCone,
    RoundSide,
    _runs_round,
    in_axes,
)
from forge_checks.shapes import RoundRect, Shape2D


class Slot(OracleKind):
    key = "slot"

    def node(
        self, item: Item, copy: Copy, face: Face | None, placed: Placed
    ) -> Node:
        assert face is not None
        if isinstance(face, RoundSide):
            return _keyway(item, copy, face)
        if isinstance(face, (RoundBall, RoundCone)):
            # On a ball's surface or a cone's side (slot.md; revision 28, step 4's twenty-seventh part), as a pocket
            # there: along its meridian (up its slope) where it runs along the host's axis, round it where along either
            # other.
            assert copy.axes is not None
            axis = face.up[1] if isinstance(face, RoundBall) else face.axis
            return flat_cut_node(self, item, copy, face, _runs_round(item, copy.axes, axis))
        return flat_cut_node(self, item, copy, face)

    def outline(self, item: Item, axes: tuple[str, str]) -> Shape2D:
        length, width = _mm(item.get("length")), _mm(item.get("width"))
        along_first = in_axes(_choice(item, "along") or "", axes) == axes[0]
        h1, h2 = (length / 2, width / 2) if along_first else (width / 2, length / 2)
        r = width / 2 if _choice(item, "ends") == "round" else 0.0
        return RoundRect(h1, h2, (r, r, r, r))

    def cut_chains(self, item: Item, copy: Copy, which: str, placed: Placed, size: float
                   ) -> tuple[list[rounds.Chain], bool, list[Node], Node | None]:  # fmt: skip
        return flat_cut_chains(self, item, copy, which, placed, size)


def _keyway(item: Item, copy: Copy, side: RoundSide) -> Node:
    """A slot round a side (slot.md, "Round a side"): its outline on the plane touching the side along the line through
    its point, a keyway's width round the side and its length along its axis (one running round it, the other way),
    from that plane in square to it to its depth."""
    length, width = _mm(item.get("length")), _mm(item.get("width"))
    r = width / 2 if _choice(item, "ends") == "round" else 0.0
    h1, h2 = (width / 2, length / 2) if _choice(item, "along") == side.axis else (length / 2, width / 2)
    return round_side_prism(copy, side, RoundRect(h1, h2, (r, r, r, r)))


ENTRY = Slot()

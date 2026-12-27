"""How the solver places a text: its entry in the ``solve`` registry (its branches moved from ``placement.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forge_spec.draft import Item
from forge_spec.draft import Text as Words
from forge_spec.font import ADVANCES, CAP_HEIGHT, missing_letters, text_width
from forge_spec.frames import cos_sin
from forge_spec.geometry import (
    FlatFace,
    rect,
)
from forge_spec.glyphs import CONTOURS
from forge_spec.items.solve._common import _choice_of, _size, degrees
from forge_spec.items.solve.protocol import SolveKind
from forge_spec.letters import ink_box, pieces

if TYPE_CHECKING:
    from forge_spec.geometry import FlatFace, Part
    from forge_spec.placement import Layout


class Text(SolveKind):
    key = "text"

    lettered = True

    def outline_fields(
        self, item: Item, axes: tuple[str, str] | None = None, k: int | None = None
    ) -> tuple[str, ...]:
        if k is None or axes is None:
            return ("height", "text")
        return ("height", "text") if k == 0 else ("height",)

    def outline(
        self, item: Item, layout: Layout, axes: tuple[str, str]
    ) -> tuple[Part, ...]:
        # The line's box in the pinned font: its letters' advances, a capital
        # tall (docs/definitions/text.md). Letters the font lacks are the
        # spec checks' to report; here they take no room.
        text = item.get("text")
        letters = text.text if isinstance(text, Words) else ""
        height = _size(item, "height")
        width = text_width(
            "".join(ch for ch in letters if not missing_letters(ch)), height
        )
        return (rect(width / 2, height / 2),)

    def turnable(
        self, item: Item, layout: Layout, axes: tuple[str, str]
    ) -> tuple[float, float, float] | None:
        (line,) = self.outline(item, layout, axes)
        return line.half[0], line.half[1], 0.0

    def covers(self, item: Item, layout: Layout, face: FlatFace) -> tuple[Part, ...]:
        """Letters cover their ink's box: placed by their box (text.md), their ink reaches past it (a j's tail, an f's hook).

        The ink's box (forge_spec.letters) is what must lie on the face and
        clear of what else is on it (docs/V2-stage4.md, 7.1). The letters run
        left to right along up (the face's second axis) cross outward.
        """
        text = item.get("text")
        letters = "".join(
            ch
            for ch in (text.text if isinstance(text, Words) else "")
            if not missing_letters(ch)
        )
        height = _size(item, "height")
        ink = ink_box(letters, height)
        if ink is None:
            return ()
        (x0, y0), (x1, y1) = ink
        up, out = face.frame.v, face.frame.n
        right = (
            up[1] * out[2] - up[2] * out[1],
            up[2] * out[0] - up[0] * out[2],
            up[0] * out[1] - up[1] * out[0],
        )
        sign = face.frame.across(right)[0]
        middle = text_width(letters, height) / 2
        return (
            rect(
                (x1 - x0) / 2,
                (y1 - y0) / 2,
                sign * ((x0 + x1) / 2 - middle),
                (y0 + y1) / 2 - height / 2,
            ),
        )

    def embossed(self, item: Item) -> bool:
        return _choice_of(item, "mode") == "emboss"


#: Points along each curved stretch of a letter it is tried at.
_CURVE_STEPS = 4


def letter_pieces(item: Item, face: FlatFace, at: tuple[float, float]) -> list[tuple[str, list[tuple[float, float]]]]:
    """Each connected piece of a line's letters (an i's stem and its dot apart), as points round its outline on its
    face, along the face's axes, the line's middle at ``at``."""
    text = item.get("text")
    letters = [ch for ch in (text.text if isinstance(text, Words) else "") if not missing_letters(ch)]
    height = _size(item, "height")
    scale = height / CAP_HEIGHT
    up, out = face.frame.v, face.frame.n
    right = (up[1] * out[2] - up[2] * out[1], up[2] * out[0] - up[0] * out[2], up[0] * out[1] - up[1] * out[0])
    sign = face.frame.across(right)[0]
    middle = text_width("".join(letters), height) / 2
    place = item.get("place")
    turn = getattr(place, "turn", None)
    c, s = cos_sin(degrees(turn)) if turn is not None else (1.0, 0.0)
    found: list[tuple[str, list[tuple[float, float]]]] = []
    advance = 0
    for letter in letters:
        contours = []
        for contour in CONTOURS[letter]:
            points: list[tuple[float, float]] = []
            for a, bend, b in pieces(contour):
                for k in range(1 if bend is None else _CURVE_STEPS):
                    t = k / _CURVE_STEPS
                    q = bend or a
                    points.append(tuple((1 - t) * (1 - t) * a[i] + 2 * t * (1 - t) * q[i] + t * t * b[i]  # type: ignore[arg-type]
                                        if k else a[i] for i in (0, 1)))  # fmt: skip
            contours.append(points)
        for n, points in enumerate(contours):
            if any(_within(points[0], other) for m, other in enumerate(contours) if m != n):
                continue  # a hole in it
            laid = [(sign * ((advance + x) * scale - middle), y * scale - height / 2) for x, y in points]
            found.append((letter, [(at[0] + c * u - s * v, at[1] + s * u + c * v) for u, v in laid]))
        advance += ADVANCES[letter]
    return found


def _within(p: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Whether a point is inside a closed run of points."""
    inside = False
    for (x0, y0), (x1, y1) in zip(polygon, [*polygon[1:], polygon[0]], strict=True):
        if (y0 > p[1]) != (y1 > p[1]) and p[0] < x0 + (p[1] - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


ENTRY = Text()

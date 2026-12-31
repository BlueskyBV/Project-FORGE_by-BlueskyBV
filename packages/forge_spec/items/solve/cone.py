"""How the solver places a cone: its entry in the ``solve`` registry (its branches moved from ``placement.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from forge_numeric import scalar as fs

from forge_spec.draft import (
    EdgeSet,
    Item,
)
from forge_spec.geometry import (
    EPS,
    ConeFace,
    DepthModel,
    FlatFace,
    Taper,
    Turned,
    Vec,
    disc,
)
from forge_spec.items.solve._common import (
    _INDEX,
    _add,
    _bounds_round,
    _dir,
    _item_values,
    _length_of,
    _round_faces,
    _size,
    _with,
    in_rod,
)
from forge_spec.items.solve.protocol import SolveKind
from forge_spec.outline import Line, Shape, turned_depth
from forge_spec.problems import pointer

if TYPE_CHECKING:
    from collections.abc import Mapping

    from forge_spec.geometry import Part
    from forge_spec.items.solve._common import Hollowing
    from forge_spec.placement import Instance, Layout


def cone_hollow(base: float, top: float, length: float, t: float, low: float, high: float) -> tuple[float, float, float]:
    """A hollowed cone's hollow along its axis (shell.md, "cone"): where it starts and ends, from the -end, and its slant.

    The side wall is ``t`` thick square to the side, so the hollow's radius at
    a height is the cone's there less ``t`` times the slant (the side's length
    over the cone's: :func:`hollow_radius`). It runs from ``low``, the -end's
    wall, to ``length - high``, the +end's; of a cone that comes to a point
    (``top`` 0), to where its hollow does.

    >>> start, end, slant = cone_hollow(20.0, 25.0, 60.0, 2.0, 3.0, 0.0)
    >>> round(start, 9), round(end, 9), round(hollow_radius(20.0, 25.0, 60.0, 2.0, slant, start), 6)
    (3.0, 60.0, 18.243068)
    >>> [round(x, 6) for x in cone_hollow(20.0, 0.0, 60.0, 2.0, 2.0, 0.0)]
    [2.0, 53.675445, 1.054093]
    """
    slant = fs.hypot(length, top - base) / length
    return low, length - high if top > EPS else length * (1.0 - t * slant / base), slant


def hollow_radius(base: float, top: float, length: float, t: float, slant: float, s: float) -> float:
    """The hollow's radius ``s`` along a hollowed cone's axis from its -end: the cone's there less its side wall."""
    return base + (top - base) * s / length - t * slant


def walled(model: DepthModel | None, wall: float) -> Taper | None:
    """The material under a hollowed cone's closed end (frame.md, "A hollowed body's face"): its wall's thickness, and
    where the cone's own falls below that towards its larger end's rim (past where its flank is the wall's height), the
    cone's own, falling as before to nothing at the rim.

    >>> walled(Taper(15.0, 25.0, 60.0), 3.0)
    Taper(flat=24.5, edge=25.0, own=3.0)
    """
    if not isinstance(model, Taper):
        return None
    return Taper(model.edge - wall * (model.edge - model.flat) / model.own, model.edge, wall)


class Cone(SolveKind):
    key = "cone"

    @property
    def on_round_side(self) -> bool:
        """It stands round a round side, on a ball's surface and on a cone's side as a boss there does (V2-stage4b-0c.md
        3.5, revision 28, step 4's thirty-second part); round a side and on a cone's side its foot follows its taper,
        where that meets them all round (taper_foot; its thirty-seventh part)."""
        return True

    @property
    def on_ball(self) -> bool:
        return True

    def taper_foot(self, item: Item) -> tuple[float, float, float] | None:
        """Round a side or on a cone's side, its foot follows its taper: one cone with it, its side running on down to
        what it stands on (as wide as its base, its rim touched them along their axis, where its foot had no height)."""
        return _size(item, "base_diameter") / 2, _size(item, "top_diameter") / 2, _size(item, "length")

    def far_face(self, up: str) -> str:
        """Its far end, where it stands round a side, on a ball or on a cone."""
        return "+end"

    rises_by = ("length",)
    round = True
    axial = True

    def outline_fields(
        self, item: Item, axes: tuple[str, str] | None = None, k: int | None = None
    ) -> tuple[str, ...]:
        return ("base_diameter",)

    def outline(
        self, item: Item, layout: Layout, axes: tuple[str, str]
    ) -> tuple[Part, ...]:
        return (disc(max(_size(item, "diameter"), _size(item, "base_diameter")) / 2),)

    widens_by = ("top_diameter", "length", "height")

    def rises_square(self, item: Item) -> bool:
        """Tapering, its side leaves its foot's rim at a slant."""
        top = _length_of(item, "top_diameter")
        return top is None or abs(top - _size(item, "base_diameter")) <= EPS

    def widest(self, item: Item, layout: Layout, axes: tuple[str, str], height: float) -> tuple[Part, ...] | None:
        """Wider at its top than its base: as wide as it is ``height`` up its axis (its top past its length)."""
        base = (_length_of(item, "diameter") or _length_of(item, "outer_diameter") or _size(item, "base_diameter")) / 2
        top, length = _length_of(item, "top_diameter"), _length_of(item, "length") or _size(item, "height")
        if top is None or top / 2 <= base + EPS or length <= 0.0:
            return None
        return (disc(base + (top / 2 - base) * min(height, length) / length),)

    def stand(self, item: Item, base: Vec, up: str, axes: tuple[str, str], key: tuple[str, int], layout: Layout,
              host: str | None, joined: str) -> tuple[Vec, Vec, str, dict[str, str]]:  # fmt: skip
        length = _length_of(item, "length") or _size(item, "height")
        outer = (_length_of(item, "diameter") or _length_of(item, "outer_diameter")
                 or _size(item, "base_diameter")) / 2  # fmt: skip
        top = _length_of(item, "top_diameter")
        inner = _size(item, "inner_diameter") / 2
        # A cone wider at its top than its base is as wide as its top.
        lo, hi = _bounds_round(base, up, length, max(outer, (top or 0.0) / 2))
        layout.faces[key] = _round_faces(item, base, up, length, outer,
                                         None if top is None else top / 2, inner)  # fmt: skip
        # Its tapered side takes a hole, a boss or a post, round it and along it (item 3b's third step).
        top_r = outer if top is None else top / 2
        diameters = tuple((item.id, n) for n in ("base_diameter", "top_diameter") if item.get(n) is not None)
        lengths = tuple((item.id, n) for n in ("length", "height") if item.get(n) is not None)
        forward = up[0] == "+"
        layout.faces[key]["side"] = ConeFace(
            "side", up[1], base if forward else _add(base, _dir(up), length), length,
            outer if forward else top_r, top_r if forward else outer,
            None if host is None else ("start" if forward else "end"), ("-end", "+end") if forward else ("+end", "-end"),
            radius_sources=diameters, length_sources=lengths, depth_sources=diameters + lengths)  # fmt: skip
        if "+end" not in layout.faces[key]:
            layout.close(
                key,
                "+end",
                "fault",
                f"{item.id} comes to a point; it has no +end face",
            )
        return lo, hi, "+end", {}

    def open_faces_allowed(self, item: Item) -> set[str]:
        return {"-end"} if _size(item, "top_diameter") <= EPS else {"+end", "-end"}

    def floor_fault(self, item: Item, outer: set[str], open_faces: set[str], floored: list[str],
                    shell: Item) -> str | None:  # fmt: skip
        if open_faces and _size(item, "top_diameter") <= EPS:
            return (f"a floor is the wall opposite an opening, and {item.id} comes to a point opposite {shell.id}'s: "
                    "leave the floor out")  # fmt: skip
        if not floored:
            return (f"a floor is the wall opposite an opening, and {shell.id} has "
                    + ("no opening" if not open_faces else f"none with a wall opposite ({sorted(open_faces)})")
                    + ": leave the floor out")  # fmt: skip
        return None

    def rim(self, item: Item, face: FlatFace, h: Hollowing, cavity: tuple[Vec, Vec] | None,
            rounded: Mapping[frozenset[str], tuple[float, bool]]) -> FlatFace | None:  # fmt: skip
        """An open end's rim: a ring round the hollow's mouth, as wide as the side wall is there across it. Under it the
        wall slopes: from the ring down the line there to where it leaves the wall, as under a revolution's end."""
        base, top, length = _size(item, "base_diameter") / 2, _size(item, "top_diameter") / 2, _size(item, "length")
        pointed = top <= EPS
        thickness = h.thickness
        low = 0.0 if "-end" in h.open_faces else h.floor if "+end" in h.open_faces else thickness
        high = 0.0 if "+end" in h.open_faces or pointed else h.floor if "-end" in h.open_faces else thickness
        start, end, slant = cone_hollow(base, top, length, thickness, low, high)
        a = hollow_radius(base, top, length, thickness, slant, start)
        b = 0.0 if pointed else hollow_radius(base, top, length, thickness, slant, end)
        upper = face.name == "+end"
        inner = b if upper else a
        if inner <= EPS or end - start <= EPS or a <= EPS or (b <= EPS and not pointed):
            return None  # (no hollow, which is said)
        # The wall's section, a half outline from its -end up: round it from the inside of its foot.
        corners = [(a, 0.0)] if low <= 0.0 else [(0.0, low), (0.0, 0.0)]
        corners += [(base, 0.0), (top, length)]
        if high > 0.0 or pointed:
            corners += [] if pointed else [(0.0, length)]
            corners.append((0.0, end))
        if not pointed:
            corners.append((b, end))
        if low > 0.0:
            corners.append((a, start))
        wall = Shape(tuple(Line(p, q) for p, q in zip(corners, corners[1:] + corners[:1], strict=True) if fs.dist(p, q) > EPS))
        # What the cone stands on, under it where the line runs right through: what was under its end past its own height.
        extra = max(face.depth_below - length, 0.0) if upper else 0.0
        return replace(face, shape="annulus", inner_radius=inner, depth_model=Turned(wall, upper, extra),
                       depth_below=turned_depth(wall, upper, inner, face.half[0], extra)[1])  # fmt: skip

    def hollow(self, item: Item, key: tuple[str, int], lo: Vec, hi: Vec, up: str, layout: Layout,
               fields: dict[str, str], h: Hollowing) -> None:  # fmt: skip
        """A hollowed cone (shell.md, "cone"): its hollow a cone of its own, its side wall ``thickness`` thick square to
        the side, each end's wall from that end (none where open, ``floor`` opposite an opening); of a cone that comes to
        a point, it does too. Its ends take what an end takes, the wall under them, and the rim of an open one
        (:meth:`rim`); its inside takes nothing yet, and its edges aren't rounded or bevelled yet."""
        shell_at, t = h.shell_at, h.thickness
        base, top, length = _size(item, "base_diameter") / 2, _size(item, "top_diameter") / 2, _size(item, "length")
        pointed = top <= EPS
        plus, minus = 0.0 if pointed else h.wall("+end", "-end"), h.wall("-end", "+end")
        start, end, slant = cone_hollow(base, top, length, t, minus, plus)
        a = hollow_radius(base, top, length, t, slant, start)
        b = 0.0 if pointed else hollow_radius(base, top, length, t, slant, end)
        if end - start <= EPS or a <= EPS or (b <= EPS and not pointed):
            layout.problem("cant", shell_at + pointer("thickness"), f"{t:g} mm walls leave no hollow inside {item.id}",
                           [h.thickness_value, h.floor_value,
                            *_item_values(item, "base_diameter", "top_diameter", "length")])  # fmt: skip
            return
        faces = layout.faces[key]
        for name, depth in (("+end", plus), ("-end", minus)):
            face = faces.get(name)
            if isinstance(face, FlatFace):
                faces[name] = _with(face, depth_below=depth, depth_model=walled(face.depth_model, depth),
                                    depth_sources=h.walls)  # fmt: skip
        side = faces.get("side")
        if isinstance(side, ConeFace):  # its side takes things to its hollow (revision 28, step 4's twenty-fifth part)
            span = (start, end) if up[0] == "+" else (length - end, length - start)  # from the side's own start
            faces["side"] = replace(side, wall_t=t, hollow=span, wall_sources=h.walls)
        for n, other in enumerate(layout.items.values()):
            edges = other.get("edges")
            if isinstance(edges, EdgeSet) and edges.of == item.id:
                layout.issue("unable", pointer("items", n, "edges"),
                             f"{item.id} is hollow: Forge doesn't round or bevel a hollow cone's edges yet")  # fmt: skip
        k = _INDEX[up[1]]
        sign = 1.0 if up[0] == "+" else -1.0  # from the -end towards the +end
        minus_end = lo[k] if sign > 0 else hi[k]
        for name, s, radius in (("+end", end, b), ("-end", start, a)):
            face = faces.get(name)
            if isinstance(face, FlatFace) and name not in h.open_faces:
                # Closed: the hollow's section where its wall's inner face would be.
                centre = list(face.centre)
                centre[k] = minus_end + sign * s
                layout.insides[(key[0], key[1], name)] = replace(
                    face, centre=(centre[0], centre[1], centre[2]), half=(radius, radius), depth_model=None)
        widest = max(a, b)
        middle = [(lo[i] + hi[i]) / 2 for i in range(3)]
        inner_lo = [middle[i] - widest for i in range(3)]
        inner_hi = [middle[i] + widest for i in range(3)]
        ends = sorted((minus_end + sign * start, minus_end + sign * end))
        inner_lo[k], inner_hi[k] = ends[0], ends[1]
        layout.cavities[key] = ((inner_lo[0], inner_lo[1], inner_lo[2]), (inner_hi[0], inner_hi[1], inner_hi[2]))

    def edges(self, which: str, up: str) -> list[tuple[str, str]]:
        rims = {"top": [("+end", "side")], "bottom": [("-end", "side")]}
        rims["both"] = rims["top"] + rims["bottom"]
        return rims.get(which, [])


    def holds_point(self, item: Item, copy: Instance, p: Vec, layout: Layout) -> bool:
        return in_rod(copy, p, _size(item, "length"), _size(item, "base_diameter") / 2,
                      top=_size(item, "top_diameter") / 2)


ENTRY = Cone()

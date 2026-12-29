"""V2: every plain combination, one after another: what stands on or is cut into each face a person would use, its edges
rounded or bevelled each way and in each order, hollowed or not (docs/V2-stage4b-0c.md 3.5, revision 28, step 4's
eighty-fifth part).

The broad fuzz (``v2_fuzz``) draws at random, so what is common is met often
and any one plain part perhaps never. Here none is left out: each host's
face (:data:`HOSTS`), each thing on it (:data:`STANDING`, :data:`CUTS`), and
each of its treatments, at each of :data:`SIZES`. ``v2_fuzz`` runs them as its
seeds from 500,000 on (:data:`FIRST`), judged, shrunk and kept as its own are.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Iterator
from typing import Any

#: The fuzz's seed of the first combination.
FIRST = 500_000

SO = {"assumed": "so"}


def _mm(value: float) -> dict[str, Any]:
    return {"value": round(value, 3), "unit": "mm", "from": SO}


def _deg(value: float) -> dict[str, Any]:
    return {"value": round(value, 2), "unit": "deg", "from": SO}


def _choose(value: str) -> dict[str, Any]:
    return {"choose": value, "from": SO}


def _outline(*points: tuple[float, float]) -> dict[str, Any]:
    return {"start": list(points[0]), "segments": [{"line_to": list(p)} for p in (*points[1:], points[0])], "from": SO}


def _of(name: str, kind: str, **fields: Any) -> dict[str, Any]:
    """An item, its numbers lengths."""
    return {"id": name, "kind": kind, **{k: _mm(v) if isinstance(v, int | float) and not isinstance(v, bool) else v
                                         for k, v in fields.items()}}  # fmt: skip


def _at(**where: float) -> dict[str, Any]:
    return {k: _deg(v) if k in ("angle", "latitude") else {"offset": _mm(v)} for k, v in where.items()}


_ELL = _outline((-20, -15), (20, -15), (20, 5), (0, 5), (0, 15), (-20, 15))
#: What is made first, the face of it things are put on, and where there.
HOSTS: dict[str, tuple[tuple[dict[str, Any], ...], tuple[str, str], dict[str, Any]]] = {
    "a plate": ((_of("h", "block", length=40, width=30, height=10),), ("h", "+z"), {}),
    "a block's side": ((_of("h", "block", length=40, width=30, height=20),), ("h", "+x"), _at(u=2)),
    "a rod's side": ((_of("h", "cylinder", diameter=30, length=40),), ("h", "side"), _at(angle=30, z=3)),
    "a rod's end": ((_of("h", "cylinder", diameter=36, length=20),), ("h", "+end"), _at(u=2)),
    "a cone's side": ((_of("h", "cone", base_diameter=30, top_diameter=18, length=40),), ("h", "side"), _at(angle=30)),
    "a cone's end": ((_of("h", "cone", base_diameter=20, top_diameter=34, length=20),), ("h", "+end"), {}),
    "a ball": ((_of("h", "sphere", diameter=36, portion=_choose("whole")),), ("h", "surface"), _at(latitude=30, angle=20)),
    "a dome": ((_of("h", "sphere", diameter=40, portion=_choose("upper_half")),), ("h", "surface"), _at(latitude=50, angle=30)),
    "a dome's flat": ((_of("h", "sphere", diameter=40, portion=_choose("upper_half")),), ("h", "-end"), _at(u=3)),
    "a tube's side": ((_of("h", "tube", outer_diameter=36, inner_diameter=20, length=40),), ("h", "side"), _at(angle=100)),
    "a tube's bore": ((_of("h", "tube", outer_diameter=50, inner_diameter=36, length=40),), ("h", "bore"), _at(angle=200)),
    "a tube's end": ((_of("h", "tube", outer_diameter=50, inner_diameter=16, length=20),), ("h", "+end"), _at(u=16.5)),
    "an outline's end": ((_of("h", "extrusion", profile=_ELL, length=12),), ("h", "+end"), _at(u=-10, v=2)),
    "a pocket's floor": ((_of("h", "block", length=40, width=40, height=18),
                          _of("k", "pocket", on={"item": "h", "face": "+z"}, shape=_choose("rectangle"), length=30, width=26,
                              depth=6, place={})), ("k", "bottom"), {}),
    "a hollow's floor": ((_of("h", "block", length=40, width=36, height=20),
                          _of("s", "shell", of="h", thickness=5, open={"faces": ["+z"], "from": SO})), ("h", "inner -z"), {}),
    "a leaning boss's end": ((_of("h", "block", length=40, width=30, height=10),
                              _of("b", "boss", diameter=18, height=12, on={"item": "h", "face": "+z"}, place={}, tilt=_deg(20),
                                  tilt_towards=_choose("+u"))), ("b", "+end"), {}),
}  # fmt: skip

#: What stands there, and the edge sets of it a person rounds; and whether it may be hollowed.
STANDING: dict[str, tuple[dict[str, Any], tuple[str, ...], bool]] = {
    "block": ({"length": 9, "width": 7, "height": 8}, ("vertical", "top", "all", "joint"), True),
    "post": ({"length": 9, "width": 7, "height": 8}, ("vertical", "top", "joint"), False),
    "cylinder": ({"diameter": 8, "length": 8}, ("top", "joint"), True),
    "boss": ({"diameter": 8, "height": 8}, ("top", "joint"), False),
    "tube": ({"outer_diameter": 12, "inner_diameter": 4, "length": 8}, ("top", "joint"), False),
    "cone": ({"base_diameter": 10, "top_diameter": 6, "length": 8}, ("top", "joint"), True),
    "rib": ({"length": 11, "thickness": 5, "height": 7, "along": _choose("u")}, ("vertical", "top", "joint"), False),
    "tab": ({"length": 9, "width": 9, "thickness": 5, "thickness_along": _choose("u"), "end": _choose("square")},
            ("vertical", "top", "joint"), False),
    "round tab": ({"length": 10, "width": 9, "thickness": 5, "thickness_along": _choose("u"), "end": _choose("round")},
                  ("top", "joint"), False),
    "sphere": ({"diameter": 9, "portion": _choose("whole")}, ("joint",), False),
    "extrusion": ({"length": 8, "profile": _outline((-5, -4), (5, -4), (5, 0), (0, 0), (0, 4), (-5, 4))}, ("vertical", "top"), False),
    "revolution": ({"profile": _outline((0, 0), (5, 0), (5, 4), (3, 8), (0, 8))}, ("top",), False),
}  # fmt: skip
#: What is cut there, and the edge sets of it.
CUTS: dict[str, tuple[dict[str, Any], tuple[str, ...]]] = {
    "hole": ({"diameter": 6, "depth": 4}, ("top",)),
    "hole through": ({"diameter": 6, "depth": {"through": True, "from": SO}}, ("top",)),
    "counterbored hole": ({"diameter": 4, "depth": {"through": True, "from": SO},
                           "counterbore": {"diameter": _mm(7), "depth": _mm(2)}}, ("top",)),
    "countersunk hole": ({"diameter": 4, "depth": {"through": True, "from": SO},
                          "countersink": {"diameter": _mm(7), "angle": _deg(90)}}, ("top",)),
    "slot": ({"width": 5, "length": 10, "along": _choose("u"), "ends": _choose("round"), "depth": 4}, ("top",)),
    "square slot": ({"width": 5, "length": 10, "along": _choose("u"), "ends": _choose("square"), "depth": 4}, ("top",)),
    "pocket": ({"shape": _choose("rectangle"), "length": 9, "width": 7, "depth": 4}, ("top", "bottom")),
    "rounded pocket": ({"shape": _choose("rectangle"), "length": 9, "width": 7, "corner_radius": 2.5, "depth": 4}, ("top", "bottom")),
    "round pocket": ({"shape": _choose("circle"), "diameter": 8, "depth": 4}, ("top", "bottom")),
    "hexagon pocket": ({"shape": _choose("hexagon"), "across_flats": 7, "depth": 4}, ("top", "bottom")),
}  # fmt: skip
#: How big the roundings are (mm): an ordinary one, and one as big as a person would dare.
SIZES = (1.0, 1.9)
_WALL = 1.2


def _rounding(name: str, op: str, which: str, size: float, host: str) -> dict[str, Any]:
    edges: dict[str, Any] = {"of": "x", "which": which}
    if which == "joint":
        edges["where_meets"] = host
    return _of(name, op, **{"radius" if op == "fillet" else "size": size}, edges=edges)


def _treatments(sets: tuple[str, ...], hollows: bool, size: float, host: str) -> Iterator[list[dict[str, Any]]]:
    """What is done to one: nothing (once), one set of its edges either way, two in each order, and it hollowed after."""
    shell = _of("w", "shell", of="x", thickness=_WALL, open={"faces": [], "from": SO})
    if size == SIZES[0]:
        yield []
        if hollows:
            yield [shell]
    for op, which in itertools.product(("fillet", "chamfer"), sets):
        yield [_rounding("r", op, which, size, host)]
        if hollows and which != "joint":
            yield [_rounding("r", op, which, size, host), shell]
    for first, second in itertools.permutations(sets, 2):
        if "all" in (first, second) and "joint" not in (first, second):
            continue  # some of its edges twice
        for op, then in itertools.product(("fillet", "chamfer"), repeat=2):
            yield [_rounding("r", op, first, size, host), _rounding("t", then, second, size, host)]


@functools.cache
def grid() -> tuple[tuple[str, tuple[dict[str, Any], ...]], ...]:
    """Every combination, in one order: what it is, and its items."""
    found = []
    for (host, (made, (of, face), place)), size in itertools.product(HOSTS.items(), SIZES):
        on = {"on": {"item": of, "face": face}, "place": place}
        flat = face not in ("side", "bore", "surface")

        def across(fields: dict[str, Any], flat: bool = flat) -> dict[str, Any]:
            """What runs along the face's first axis, along the part's own round a side or on a ball."""
            return {k: _choose("z") if k in ("along", "thickness_along") and not flat else v for k, v in fields.items()}

        for name, (fields, sets, hollows) in STANDING.items():
            kind = name.split()[-1]
            for n, treated in enumerate(_treatments(sets, hollows, size, of)):
                found.append((f"{name} on {host}, {size:g} mm, {n}", (*made, _of("x", kind, **across(fields), **on), *treated)))
        for name, (fields, sets) in CUTS.items():
            kind = name.split()[0 if name == "hole through" else -1]
            for n, treated in enumerate(_treatments(sets, False, size, of)):
                found.append((f"{name} in {host}, {size:g} mm, {n}", (*made, _of("x", kind, **across(fields), **on), *treated)))
    return tuple(found)


def of_seed(seed: int) -> list[dict[str, Any]]:
    """The seed's combination's items; the last past the last."""
    every = grid()
    return list(every[min(seed - FIRST, len(every) - 1)][1])

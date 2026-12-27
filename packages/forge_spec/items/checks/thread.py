"""What the spec checks read of a thread: its entry in the ``checks`` registry (its branches moved from ``checks.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

import math

from forge_numeric import scalar as fs

from forge_spec.draft import EdgeSet, Item, PartSpec, Text
from forge_spec.geometry import EPS
from forge_spec.items.checks._common import Collect
from forge_spec.items.checks.protocol import SpecCheckKind
from forge_spec.placement import Instance, Layout, mm
from forge_spec.problems import pointer
from forge_spec.tables import TAPPED, metric_size
from forge_spec.values import Value


class Thread(SpecCheckKind):
    key = "thread"

    def physical(
        self, spec: PartSpec, item: Item, at: str, layout: Layout, c: Collect
    ) -> None:
        from forge_spec.items.checks import SPEC_CHECKS

        designation = item.get("designation")
        size = metric_size(designation.text) if isinstance(designation, Text) else None
        if isinstance(designation, Text) and size is None:
            c.add("unable", at + pointer("designation"),
                  f"Forge knows metric threads (M3, M8x1.25); not {designation.text!r} yet")  # fmt: skip
            return
        of = item.get("of")
        target = spec.item(of) if isinstance(of, str) else None
        if target is None or not SPEC_CHECKS[target.kind].threadable:
            what = (
                f"{of!r} is a {target.kind}"
                if target is not None
                else f"there is no item {of!r}"
            )
            c.fault(
                at + pointer("of"), f"a thread goes on a cylinder or a boss; {what}"
            )
            return
        assert size is not None
        if size[1] is None and size[0] not in TAPPED:
            c.add("unable", at + pointer("designation"),
                  f"Forge knows the coarse pitches of {', '.join(TAPPED)}; an {size[0]} "
                  f"needs its pitch named ({size[0]}x...)")  # fmt: skip
            return
        nominal = float(size[0][1:])
        diameter = target.get("diameter")
        if isinstance(diameter, Value) and abs(mm(diameter) - nominal) > max(
            0.3, 0.05 * nominal
        ):
            c.problem("question", at + pointer("designation"),
                      f"an {size[0]} thread is {nominal:g} mm across; {target.id} is {mm(diameter):g} mm",
                      diameter, designation)  # fmt: skip
        length = item.get("length")
        room = target.get("length") or target.get("height")
        if (
            isinstance(length, Value)
            and isinstance(room, Value)
            and mm(length) > mm(room) + 1e-9
        ):
            c.problem("cant", at + pointer("length"),
                      f"a {mm(length):g} mm thread is longer than {target.id} ({mm(room):g} mm)", length, room)  # fmt: skip
            return
        pitch = size[1] if size[1] is not None else TAPPED[size[0]][0]
        if _rounded_away(spec, item, target, length, room, pitch, at, c):
            return
        if isinstance(diameter, Value) and isinstance(room, Value):
            whole = mm(room)
            _in_its_way(spec, item, target, mm(diameter) / 2, pitch,
                        (whole - mm(length) if isinstance(length, Value) else 0.0, whole), layout, at, c)


def _rounded_away(spec: PartSpec, item: Item, target: Item, length: object, room: object, pitch: float, at: str,
                  c: Collect) -> bool:  # fmt: skip
    """A thread its rod's rounded or bevelled end leaves less than a turn of: asked about.

    A thread runs from its rod's +end, and is cut into the end as it was
    rounded or bevelled (frame.md): past the round, the rod is as wide as
    the thread. A fuzz's M20 thread 8 mm long on a rod whose end was
    bevelled 10 mm, to a point, had no rod to be cut into (V2-stage4b-0c.md
    3.5, revision 28, step 4's seventy-eighth part).
    """
    if not isinstance(room, Value):
        return False
    long = mm(length) if isinstance(length, Value) else mm(room)
    for other in spec.items:
        edges, size = other.get("edges"), other.get("size") or other.get("radius")
        if not isinstance(edges, EdgeSet) or edges.of != target.id or not isinstance(size, Value):
            continue
        if edges.which not in ("top", "both", "all"):
            continue
        if long - mm(size) < pitch - EPS:
            c.problem("question", at + pointer("length"),
                      f"{other.id} takes {mm(size):g} mm of {target.id} from its end, where {item.id} is {long:g} mm "
                      "long: less than a turn of it is left to cut. Should the thread be longer, or the end's rounding "
                      "smaller?", length if isinstance(length, Value) else room, size)  # fmt: skip
            return True
    return False


#: Round a threaded rod, and along it, where its groove is looked for what else is there.
_ROUND, _ALONG = 36, 24


def _in_its_way(spec: PartSpec, item: Item, target: Item, radius: float, pitch: float, stretch: tuple[float, float],
                layout: Layout, at: str, c: Collect) -> None:  # fmt: skip
    """What else's material is where a thread's groove is cut, round its rod over the threaded stretch: asked about.

    The groove is cut into the part, after all else (frame.md): what stands
    round the rod's side there (a boss), or what its foot is carried into
    (a peg in a bore, threaded all along: the bore's wall rises round its
    foot) would be cut into too, which isn't the thread's to do, and
    OpenCascade refused it (a fuzz's M4 peg in a tube's bore: its groove
    took more than a whole rod's). Looked for in the middle of the groove's
    depth, as the generator's are (``_threaded_clear``), and just outside the
    rod, where the groove is carried past its side by a twentieth of the
    pitch (``forge_occ.ops.threads``: a boss standing round the side, all
    outside it). What is cut into the rod there is cut into the thread too
    (a hole across it), and the judge holds the thread where nothing else
    is.
    """
    from forge_spec.placement import _inside_body, _place_values

    lo, hi = stretch[0] + 0.1 * pitch, stretch[1] - 0.1 * pitch
    if hi <= lo:
        return
    for copy in layout.instances.get(target.id) or []:
        w = copy.direction or copy.normal
        k = min(range(3), key=lambda i: abs(w[i]))
        e1 = [(1.0 if i == k else 0.0) - w[k] * w[i] for i in range(3)]
        n1 = fs.hypot(*e1)
        e1 = [x / n1 for x in e1]
        e2 = [w[(i + 1) % 3] * e1[(i + 2) % 3] - w[(i + 2) % 3] * e1[(i + 1) % 3] for i in range(3)]
        points: list[tuple[float, float, float]] = []
        for rho in (radius - 0.3 * pitch, radius + pitch / 40):
            for a in range(_ROUND):
                sin, cos = fs.sincos(2 * math.pi * a / _ROUND)
                for b in range(_ALONG):
                    s = lo + (hi - lo) * b / (_ALONG - 1)
                    x, y, z = (copy.origin[i] + s * w[i] + rho * (cos * e1[i] + sin * e2[i]) for i in range(3))
                    points.append((x, y, z))
        box_lo = [min(p[i] for p in points) for i in range(3)]
        box_hi = [max(p[i] for p in points) for i in range(3)]
        for other in spec.items:
            for inst in layout.instances.get(other.id) or []:
                if (other.id, inst.index) == (target.id, copy.index):
                    continue
                if inst.lo is not None and inst.hi is not None and any(
                    inst.lo[i] > box_hi[i] + EPS or inst.hi[i] < box_lo[i] - EPS for i in range(3)
                ):
                    continue
                near = _near_it(copy.origin, w, e1, e2, inst, radius, pitch, lo, hi)
                if any(_inside_body(other, inst, p, layout) for p in (*points, *near)):
                    c.problem("question", at + pointer("of"),
                              f"{other.id} copy {inst.index + 1} is where {item.id}'s groove is cut round "
                              f"{target.id} copy {copy.index + 1}: the thread would cut into it too. Should the thread "
                              "stop short of it, or the two stand apart?",
                              item.get("length"), target.get("length") or target.get("height"),
                              *_place_values(target), *_place_values(other))  # fmt: skip
                    return


def _near_it(origin: tuple[float, float, float], w: tuple[float, float, float], e1: list[float], e2: list[float],
             inst: Instance, radius: float, pitch: float, lo: float, hi: float) -> list[tuple[float, float, float]]:
    """Points of the groove's depth and just outside the rod as finely as what is there needs: round the rod and along
    it within the box round a copy of it (a fuzz's rib 0.43 mm thick standing on an M16 rod's side, between the groove's
    points ten degrees apart, cut into by the thread, which OpenCascade refused: V2-stage4b-0c.md 3.5, revision 28,
    step 4's seventy-sixth part). None where it has no box, or reaches more than half round the rod."""
    box_lo, box_hi = inst.lo, inst.hi
    if box_lo is None or box_hi is None:
        return []
    angles, along = [], []
    for corner in ((x, y, z) for x in (box_lo[0], box_hi[0]) for y in (box_lo[1], box_hi[1])
                   for z in (box_lo[2], box_hi[2])):  # fmt: skip
        d = [corner[i] - origin[i] for i in range(3)]
        along.append(sum(d[i] * w[i] for i in range(3)))
        angles.append(fs.atan2(sum(d[i] * e2[i] for i in range(3)), sum(d[i] * e1[i] for i in range(3))))
    middle = angles[0]
    spread = [math.remainder(a - middle, 2 * math.pi) for a in angles]
    if max(spread) - min(spread) > math.pi:
        return []
    first, last = middle + min(spread), middle + max(spread)
    start, stop = max(lo, min(along)), min(hi, max(along))
    if stop < start:
        return []
    found: list[tuple[float, float, float]] = []
    for rho in (radius - 0.3 * pitch, radius + pitch / 40):
        for a in range(_FINE + 1):
            sin, cos = fs.sincos(first + (last - first) * a / _FINE)
            for b in range(_FINE + 1):
                s = start + (stop - start) * b / _FINE
                x, y, z = (origin[i] + s * w[i] + rho * (cos * e1[i] + sin * e2[i]) for i in range(3))
                found.append((x, y, z))
    return found


#: How many steps round and along the box round what is near a thread's groove it is tried in.
_FINE = 24


ENTRY = Thread()

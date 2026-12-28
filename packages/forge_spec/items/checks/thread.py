"""What the spec checks read of a thread: its entry in the ``checks`` registry (its branches moved from ``checks.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

import math

from forge_numeric import scalar as fs

from forge_spec.draft import EdgeSet, Item, On, PartSpec, Text
from forge_spec.geometry import EPS, FlatFace
from forge_spec.items.checks._common import Collect
from forge_spec.items.checks.protocol import SpecCheckKind
from forge_spec.items.solve._common import _item_values
from forge_spec.placement import (
    Instance,
    Layout,
    _outline_fields,
    _place_values,
    mm,
)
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
            low = whole - mm(length) if isinstance(length, Value) else 0.0
            if _down_to_its_joint(spec, item, target, low, pitch, at, c) or _through_its_wall(
                    spec, item, target, mm(diameter) / 2, pitch, (low, whole), layout, at, c):  # fmt: skip
                return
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


def _down_to_its_joint(spec: PartSpec, item: Item, target: Item, low: float, pitch: float, at: str,
                       c: Collect) -> bool:  # fmt: skip
    """A thread that runs down its rod into the rounding (the bevel) of the joint of its foot: asked about.

    The rounding fills the corner round the foot, out past the rod's side,
    where the groove is carried: the thread would be cut into it, and what
    is left there isn't the thread's nor the rounding's (a fuzz's M16 thread
    all along a boss, its joint bevelled 1.98 mm: V2-stage4b-0c.md 3.5,
    revision 28, step 4's seventy-eighth part).
    """
    on = target.get("on")
    for other in spec.items:
        edges, size = other.get("edges"), other.get("size") or other.get("radius")
        if not isinstance(edges, EdgeSet) or edges.which != "joint" or not isinstance(size, Value) \
                or not isinstance(on, On) or {edges.of, edges.where_meets} != {target.id, on.item}:  # fmt: skip
            continue
        if low < mm(size) - EPS:
            c.problem("question", at + pointer("length"),
                      f"{item.id} runs down to {low:g} mm from the foot of {target.id}, where {other.id} "
                      f"{'bevels' if other.get('size') is not None else 'rounds'} its joint {mm(size):g} mm up its side: "
                      f"the thread would cut into that. Should it stop {mm(size) + pitch:g} mm short of the foot?",
                      item.get("length") or target.get("length") or target.get("height"), size)  # fmt: skip
            return True
    return False


#: A thread's depth, in pitches: 5/8 of the height of the sharp 60 degree triangle (thread.md).
_DEPTH = 5 * math.sqrt(3.0) / 16
#: The least wall left under a groove (mm).
_LEFT = 0.01


def _through_its_wall(spec: PartSpec, item: Item, target: Item, radius: float, pitch: float,
                      stretch: tuple[float, float], layout: Layout, at: str, c: Collect) -> bool:  # fmt: skip
    """A thread's groove cut through the wall of its rod: hollowed thinner than the groove is deep, or a cut along the
    rod leaving less than that under its side: asked about.

    The groove opens into the hollow all along, and between two of its turns
    only a strip of the wall is left, at an end none of it holding on (a
    fuzz's M6 thread 0.54 mm deep on a rod hollowed 0.48 mm thick; an M20's
    1.35 mm deep over a hole along the rod 0.15 mm under its side, the part
    three pieces: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth
    part). A cut that comes out of the side itself, or into it, is cut into
    the thread too (thread.md).
    """
    from forge_spec.items.solve import SOLVE
    from forge_spec.placement import cut_depth

    deep = _DEPTH * pitch
    shell = layout.shells.get(target.id)
    thickness = shell.get("thickness") if shell is not None else None
    if shell is not None and isinstance(thickness, Value) and mm(thickness) < deep + _LEFT:
        c.problem("question", at + pointer("designation"),
                  f"{item.id}'s groove is {deep:.3g} mm deep, and {shell.id} leaves the wall of {target.id} "
                  f"{mm(thickness):g} mm thick: the thread would cut through it. Should the wall be thicker, or the "
                  "thread's pitch finer?", thickness)  # fmt: skip
        return True
    whole = stretch[1]
    for other in spec.items:
        entry = SOLVE[other.kind]
        if not entry.cut or entry.lettered:
            continue
        for inst in layout.instances.get(other.id) or []:
            if inst.host is None or inst.host[0] != target.id or inst.direction is not None:
                continue
            face = layout.faces.get(inst.host[:2], {}).get(inst.host[2])
            rod = next((i for i in layout.instances.get(target.id) or [] if i.index == inst.host[1]), None)
            if not isinstance(face, FlatFace) or rod is None or inst.host[2] not in ("+end", "-end"):
                continue
            face, here = face.upright(), inst.local or inst
            long = cut_depth(other, here, layout) or whole
            lo, hi = (whole - long, whole) if inst.host[2] == "+end" else (0.0, long)
            if min(hi, stretch[1]) - max(lo, stretch[0]) <= EPS:
                continue
            p1, p2 = face.frame.on(here.origin)
            far = max((fs.hypot(p1 + q.centre[0], p2 + q.centre[1]) + q.half[0] if q.disc else
                       max(fs.hypot(p1 + q.centre[0] + s * q.half[0], p2 + q.centre[1] + t * q.half[1])
                           for s in (-1.0, 1.0) for t in (-1.0, 1.0))
                       for q in entry.outline(other, layout, face.axes)), default=0.0)  # fmt: skip
            if radius - deep - _LEFT < far < radius:
                c.problem("question", at + pointer("designation"),
                          f"{item.id}'s groove is {deep:.3g} mm deep, and {other.id} copy {inst.index + 1}, cut along "
                          f"{target.id}, leaves {radius - far:.3g} mm of wall under its side: the thread would cut "
                          "through it. Should the cut be further in, or smaller?",
                          *_place_values(other), *_item_values(other, *_outline_fields(other)))  # fmt: skip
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
    from forge_spec.placement import _inside_body

    lo, hi = stretch[0] + _JUST, stretch[1] - _JUST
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
#: How far inside a threaded stretch's ends its groove is looked for what else is there: what only touches them isn't in
#: it (mm; a fuzz's peg standing round an M3 rod, 0.02 mm of its foot over the thread's end, cut there and held).
_JUST = 1e-3


ENTRY = Thread()

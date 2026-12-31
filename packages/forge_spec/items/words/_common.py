"""The template helpers every kind's sentence is worded with (the ``words`` role's shared leaf: it imports neither the kinds' modules nor ``render.py``).

Moved from ``render.py`` at stage 4b.0b's step 3, unchanged. The position
along an axis and a pattern's words (``_axis``, ``_place``) are the pattern
kind's modes, moved again at step 5 (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from forge_spec.draft import (
    At,
    AxisPosition,
    Choice,
    EdgeRule,
    EdgeSet,
    Faces,
    FieldValue,
    Item,
    On,
    Orientation,
    Place,
    Profile,
    Start,
    Symmetric,
    Text,
    Through,
    UpTo,
)
from forge_spec.edge_names import one_by_one, said
from forge_spec.items.words.pattern import PATTERN_WORDS
from forge_spec.values import Count, Provenance, Source, Value


def _n(x: float) -> str:
    """A number as the shortest text that reads back as exactly it.

    Two values that differ never print alike, so the person confirms what
    the spec holds, not a rounding of it.
    """
    if x == 0:
        return "0"
    text = repr(float(x))
    return text[:-2] if text.endswith(".0") else text


def _tag(p: Provenance) -> str:
    if p.source is Source.ASSUMED:
        return " (assumed)"
    if p.source is Source.TABLE:
        return f" (table {p.table})"
    if p.source is Source.DERIVED:
        return f" (= {p.formula})"
    return ""


def _v(value: object) -> str:
    """A value with its unit, tolerance and source."""
    if isinstance(value, Count):
        return f"{value.n}{_tag(value.provenance)}"
    if not isinstance(value, Value):
        return "?"
    text = f"{_n(value.nominal)} {value.unit}"
    if value.tolerance is not None:
        text += f" +{_n(value.tolerance.plus)}/-{_n(value.tolerance.minus)}"
    return text + _tag(value.provenance)


def _c(value: object) -> str:
    """A choice, with its source."""
    if isinstance(value, Choice):
        return f"{value.value.upper() if len(value.value) == 1 else value.value}{_tag(value.provenance)}"
    return "?"


def _axis(axis: str, position: AxisPosition, pattern: str | None = None) -> str:
    """A position along one axis, said as the solver measures it (docs/definitions/place.md).

    From an edge, a row, grid or rectangle of copies is measured to its
    nearest copy, a circle of them to its centre.
    """
    if position.mode == "centred":
        return f"centred along {axis.upper()}" + (
            _tag(position.provenance) if position.provenance else ""
        )
    distance = _v(position.distance)
    if position.mode == "offset":
        return f"offset {distance} along {axis.upper()} from the centre"
    whose = "its" if pattern is None else "the nearest one's"
    to = f"{whose} centre" if position.to == "centre" else f"{whose} near edge"
    if pattern is not None and PATTERN_WORDS[pattern].placed_by_circle:
        to = "the circle's centre"
    return f"{distance} from the {position.side} edge to {to}" + (
        "" if position.to_given else " (assumed)"
    )


def _place(place: Place | None) -> str:
    if place is None:
        return "where the solver puts it (see the assumptions)"
    kind = place.pattern.kind if place.pattern is not None else None
    parts = [_axis(axis, pos, kind) for axis, pos in sorted(place.axes.items())]
    if place.latitude is not None:  # on a ball's surface (item 3b's second step)
        parts.append(f"at latitude {_v(place.latitude)}")
        if place.angle is not None:
            parts.append(f"{_v(place.angle)} round its pole")
    elif place.angle is not None:
        parts.append(f"at {_v(place.angle)} around the axis")
    if place.turn is not None:
        parts.append(f"turned {_v(place.turn)} in the face")
    pattern = place.pattern
    if pattern is not None:
        v, n = pattern.values, pattern.counts
        axis = (pattern.axis or "?").upper() + (
            _tag(pattern.axis_provenance) if pattern.axis_provenance else ""
        )

        def named(prefix: str) -> str:
            keys = sorted(
                k for k in set(v) | set(n) if k.startswith(prefix) and k != "each"
            )
            return ", ".join(
                f"{k[len(prefix) :].upper()} {_v(v[k] if k in v else n[k])}"
                for k in keys
            )

        parts.append(PATTERN_WORDS[pattern.kind].said(v, n, axis, named))
        if "each" in n:
            parts.append(f"{_v(n['each'])} at each position")
    if place.concentric:
        parts.append(f"concentric with {place.concentric}" + (
            _tag(place.concentric_provenance) if place.concentric_provenance else ""))  # fmt: skip
    return ", ".join(parts) if parts else "with no position given (see the assumptions)"


def _depth(value: object) -> str:
    if isinstance(value, Through):
        if value.next or value.as_of:  # item 2b's second step: as deep as the preview found, once it has
            stood = f", of the part as it stood once {value.as_of} was made" if value.as_of else ""
            found = "" if value.reaches is None else f" ({_n(round(value.reaches, 6))} mm deep, as the preview found it)"
            return ("right through the next face it comes out of" if value.next else "right through everything behind it") \
                + stood + found + _tag(value.provenance)
        return ("right through everything behind it" if value.everything else "right through") + _tag(value.provenance)
    if isinstance(value, UpTo):  # item 2b's first step
        back = "" if value.offset is None else f", {_v(value.offset)} short of it"
        return f"down to the plane of {value.face.item}'s {value.face.face} face{back}" + _tag(value.provenance)
    return f"{_v(value)} deep"


def _text(value: object) -> str:
    return f"{value.text!r}{_tag(value.provenance)}" if isinstance(value, Text) else "?"


def _point(p: tuple[float, float]) -> str:
    return f"({_n(p[0])}, {_n(p[1])})"


def _outline(profile: Profile) -> str:
    steps = []
    for seg in profile.segments:
        if seg.centre is None:
            steps.append(f"line to {_point(seg.to)}")
        else:
            turn = "clockwise" if seg.clockwise else "anticlockwise"
            steps.append(f"arc {turn} to {_point(seg.to)} about {_point(seg.centre)}")
    return f"the outline (mm) from {_point(profile.start)}: {', '.join(steps)}" + _tag(
        profile.provenance
    )


def _generic(value: FieldValue) -> str:
    if isinstance(value, (Value, Count)):
        return _v(value)
    if isinstance(value, Choice):
        return _c(value)
    if isinstance(value, Text):
        return _text(value)
    if isinstance(value, Faces):
        return (", ".join(value.faces) or "none") + _tag(value.provenance)
    if isinstance(value, Profile):
        return _outline(value)
    if isinstance(value, At):
        return _own_place(value, None)
    if isinstance(value, Symmetric):
        return "its length half each way" + _tag(value.provenance)
    return str(value)


@dataclass
class _Line:
    """One item's line, built from fields that are each worded once."""

    item: Item
    used: set[str] = field(default_factory=set)

    def get(self, name: str) -> FieldValue | None:
        self.used.add(name)
        return self.item.get(name)

    def v(self, name: str) -> str:
        return _v(self.get(name))

    def rest(self) -> str:
        left = [n for n in self.item.fields if n not in self.used]
        return "".join(f"; {n} {_generic(self.item.fields[n])}" for n in left)


def _own_place(place_at: At, orientation: FieldValue | None) -> str:
    """A body at its own place (schema 1.13), in words: "at x 0 (assumed), y 0 (assumed), z 15 mm, turned 90 deg about
    z about that point, fused with what is there"."""
    where = ", ".join(f"{axis} {_v(v) if v is not None else '0 (assumed)'}" for axis, v in place_at.axes())
    turned = "" if not isinstance(orientation, Orientation) else (
        ", turned " + ", then ".join(f"{_v(turn.angle)} about {_c(turn.about)}" for turn in orientation.turns)
        + " about that point")  # fmt: skip
    return f"at {where}{turned}, fused with what is there"


def _second(line: _Line, *, cut: bool = False) -> str:
    """A body's second direction (schema 1.14), in words: ", going on 5 mm behind it" or ", its length half each way
    from it"; a cut's (schema 1.15): ", going on 5 mm out of it", ", out through everything in front of it" or ", its
    depth half each way from it"; nothing for none."""
    second = line.get("second")
    if isinstance(second, Symmetric):
        return f", its {'depth' if cut else 'length'} half each way from it" + _tag(second.provenance)
    if isinstance(second, Value):
        return f", going on {_v(second)} {'out of' if cut else 'behind'} it"
    if isinstance(second, Through):
        return ", out through everything in front of it" + _tag(second.provenance)
    return ""


def _start(line: _Line, *, cut: bool = False) -> str:
    """Where an item starts (schema 1.16), in words: ", its foot 2 mm out of the face" or ", its mouth 2 mm into it";
    nothing where it starts at its face."""
    start = line.get("start")
    if not isinstance(start, Start):
        return ""
    off = start.offset
    way = "out of" if off.nominal > 0 else "into"
    from forge_units import Q

    shown = replace(off, quantity=Q(abs(off.nominal), off.unit)) if off.nominal < 0 else off
    return f", its {'mouth' if cut else 'foot'} {_v(shown)} {way} it"


def _where(line: _Line, *, cut: bool = False) -> str:
    on = line.get("on")
    place = line.get("place")
    if not isinstance(on, On):
        orientation = line.get("orientation")
        place_at = line.get("at")
        if isinstance(place_at, At):  # a body at its own place (schema 1.13)
            return f"at its own place, its origin {_own_place(place_at, orientation)}{_second(line)}"
        if not isinstance(orientation, Orientation):
            return "at the origin"
        from forge_spec.orientation import pointing, turn_of

        top = pointing(turn_of(orientation.turns), "+z")
        turns = ", then ".join(f"{_v(turn.angle)} about {_c(turn.about)}" for turn in orientation.turns)
        return (f"at the origin; the whole part, as drafted here, is then turned {turns}"
                + (f" (its own +z then points along {top})" if top is not None else ""))  # fmt: skip
    verb = "into" if cut else "on"
    tilt, towards = line.get("tilt"), line.get("tilt_towards")
    leaning = f", leaning {_v(tilt)} towards {_c(towards) if towards is not None else '?'}" if tilt is not None else ""
    return (f"{verb} the {on.face} face of {on.item}, {_place(place if isinstance(place, Place) else None)}{leaning}"
            + _start(line, cut=cut) + _second(line, cut=cut))  # fmt: skip


def _count(line: _Line) -> str:
    count = line.get("count")
    return f"{_v(count)} x " if isinstance(count, Count) else ""


def _axis_of(line: _Line) -> str:
    axis = line.get("axis")
    if isinstance(axis, Choice):
        return f", axis {_c(axis)}"
    return "" if isinstance(line.item.get("on"), On) else ", axis Z (assumed)"


def _edges(value: object) -> str:
    if isinstance(value, EdgeRule):
        return _by_rule(value)
    if not isinstance(value, EdgeSet):
        return "?"
    if value.which == "joint":
        return f"the edges where {value.of} meets {value.where_meets}"
    if one_by_one(value.which):
        return f"{value.of}'s {said(value.which)}"
    return f"the {value.which} edges of {value.of}"


def _by_rule(rule: EdgeRule) -> str:
    """Edges by a rule (schema 1.18), and how many it comes to where the preview has found them."""
    said = "every edge" if rule.every == "any" else f"every {rule.every} edge"
    if rule.between is not None:
        one, other = rule.between
        said += f" between {one} and {other}" if one != other else f" between two faces of {one}"
    if rule.round is not None:
        loop = {"outer": " (its outer edges)", "inner": " (those round what is cut into it or stands on it)"}.get(rule.loop, "")
        said += f" of {rule.round.item}'s {rule.round.face} face{loop}"
    if rule.of:
        said += f" {'of' if rule.round is None else 'that is also of'} {_listed(rule.of, 'or')}"
    if not (rule.of or rule.between or rule.round):
        said += " of the part"
    if rule.along:
        said += f" that runs along {rule.along}"
    if rule.but_not:
        said += f", but those of {_listed(rule.but_not, 'and')}"
    if rule.as_of:
        said += f", as the part stood once {rule.as_of} was made,"
    if rule.found is not None:
        said += f" ({len(rule.found)} of them{_whose(rule)})"
    return said


def _whose(rule: EdgeRule) -> str:
    """Of whose faces the edges a rule comes to are, and which of them turn in where it takes either."""
    by: dict[tuple[str, ...], int] = {}
    for edge in rule.found or ():
        by_ = tuple(dict.fromkeys(face.item for face in edge.between))
        key = next((k for k in by if {*k} == {*by_}), by_)
        by[key] = by.get(key, 0) + 1
    parts = [f"{n} {'of ' + k[0] if len(k) == 1 else f'between {k[0]} and {k[1]}'}" for k, n in by.items()]
    turned = sum(edge.turn == "inside" for edge in rule.found or ())
    inside = f"; {turned} inside" if rule.every == "any" and turned else ""
    return (": " + ", ".join(parts) if len(parts) > 1 and len(parts) < 9 else "") + inside


def _listed(names: tuple[str, ...], word: str) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} {word} {names[-1]}"


_Template = Callable[[_Line], str]

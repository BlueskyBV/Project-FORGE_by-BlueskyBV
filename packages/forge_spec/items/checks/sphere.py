"""What the spec checks read of a sphere: its entry in the ``checks`` registry (its branches moved from ``checks.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from forge_spec.draft import Choice, Item, Orientation, PartSpec
from forge_spec.items.checks._common import Collect, size_of
from forge_spec.items.checks._outlines import (
    dome_section,
    turned_bands,
    turned_limit,
    turned_runs,
)
from forge_spec.items.checks.protocol import SpecCheckKind
from forge_spec.orientation import pointing, turn_of, turned
from forge_spec.placement import Layout
from forge_spec.schema import WAY_WORDS
from forge_spec.words import NumberedBrief

#: Words after "half" that say how much of a whole ball on a face is in it, or out of it: "half sunk", "half the ball
#: sticks up".
_SUNK = frozenset({"sunk", "sink", "sinks", "sinking", "embedded", "buried", "recessed", "set", "sticks", "protrudes",
                   "proud", "showing", "exposed", "visible"})  # fmt: skip
#: How far after "half" one of them may be.
_SUNK_REACH = 4
#: A flat side or face: which way a dome sits, by the way word after it (schema.WAY_WORDS).
_FLAT_FACE = frozenset({"side", "face", "base", "bottom"})


def _plain(text: str) -> str:
    return text.lower().strip(",.;:()!?\"'")


def _portion(item: Item) -> str | None:
    portion = item.get("portion")
    return portion.value if isinstance(portion, Choice) else None


class Sphere(SpecCheckKind):
    key = "sphere"

    def physical(self, spec: PartSpec, item: Item, at: str, layout: Layout, c: Collect) -> None:
        # A dome standing on nothing sits flat side down as drafted; the part turned (schema 1.12) turns it. The way
        # the brief has its flat side face is where the part's orientation turns it, or a fault (the corpus's domes
        # "sitting flat side up", "flat side to the right side"; frame.md, "The part turned").
        if _portion(item) != "upper_half" or item.get("on") is not None:
            return
        brief = c.brief
        for s in sorted({brief.word(i).sentence for i in item.words if 0 <= i < len(brief.words)}):
            words = list(brief.sentences[s].words)
            for n, i in enumerate(words):
                if _plain(brief.word(i).text) != "flat":
                    continue
                ahead = words[n + 1 : n + 7]
                face = next((k for k, j in enumerate(ahead[:2]) if _plain(brief.word(j).text) in _FLAT_FACE), None)
                if face is None:
                    continue
                way = next((j for j in ahead[face + 1 :] if _plain(brief.word(j).text) in WAY_WORDS), None)
                if way is None:
                    continue
                if any(i in entry.words and way in entry.words for entry in spec.unable):
                    return  # the draft says so itself
                wanted = WAY_WORDS[_plain(brief.word(way).text)]
                orientation = item.get("orientation")
                motion = turn_of(orientation.turns) if isinstance(orientation, Orientation) else None
                own_place = item.get("at") is not None
                if own_place:  # a dome at its own place (schema 1.13): turned by its own turns, then the part's
                    part = turned(spec)
                    motion = part if motion is None else motion if part is None else part.after(motion)
                faces = pointing(motion, "-z") if motion is not None else "-z"
                if faces in wanted:
                    return
                said = brief.quote(tuple(range(i, way + 1)))
                if motion is None:
                    which = "it" if own_place else "the part"
                    c.add("fault", at, f"{item.id}'s flat side faces down as drafted, and the brief has it sit "
                          f"{said!r}: turn {which} so (its orientation), or say in unable that Forge can't")  # fmt: skip
                elif not isinstance(orientation, Orientation):
                    facing = faces or "none of the part's six ways"
                    c.add("fault", at, f"as the part is turned, {item.id}'s flat side faces {facing}; the brief has it "
                          f"sit {said!r} ({' or '.join(wanted)}): turn it so (its orientation)")  # fmt: skip
                else:
                    facing = faces or "none of the part's six ways"
                    c.add("fault", at + "/orientation", f"turned so, {item.id}'s flat side faces {facing}; the brief "
                          f"has it sit {said!r} ({' or '.join(wanted)})")  # fmt: skip
                return

    def held_words(self, item: Item, brief: NumberedBrief) -> tuple[int, ...]:
        # A whole ball on a face is centred on it: half of it is sunk in, half stands out (corpus C14).
        if _portion(item) != "whole" or item.get("on") is None:
            return ()
        found = []
        for i in item.words:
            if not 0 <= i < len(brief.words) or _plain(brief.word(i).text) != "half":
                continue
            ahead = range(i + 1, min(len(brief.words), i + 1 + _SUNK_REACH))
            if any(brief.word(j).sentence == brief.word(i).sentence and _plain(brief.word(j).text) in _SUNK
                   for j in ahead):  # fmt: skip
                found.append(i)
        return tuple(found)

    def rounding_limit(self, target: Item, which: str, layout: Layout) -> float | None:
        """A dome's rim's: no more than half its height, a round's ball within it (`bevel_limit` says)."""
        return size_of(target, "diameter") if which == "bottom" else None

    def bevel_limit(self, target: Item, which: str, bevel: bool, layout: Layout) -> float | None:
        """As its half outline's rim leaves some of its flat face and of its curve."""
        return turned_limit(dome_section(target), which, bevel)

    def end_bands(self, target: Item, end: str, size: float, bevel: bool) -> tuple[float, float] | None:
        return turned_bands(dome_section(target), end, size, bevel)

    def runs_along(self, target: Item, which: str, size: float, bevel: bool) -> list[tuple[object, str, float, float]]:
        return turned_runs(dome_section(target), which, size, bevel)

    def edges_missing(
        self, target: Item, which: str, layout: Layout
    ) -> tuple[str, str] | None:
        if which == "bottom":
            portion = target.get("portion")
            if isinstance(portion, Choice) and portion.value == "whole":
                return "fault", f"{target.id} is a whole ball: it has no rim to round"
        return super().edges_missing(target, which, layout)


ENTRY = Sphere()

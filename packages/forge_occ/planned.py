"""Building a plan: each item's constructions tried in order where OpenCascade refuses one (docs/V2-stage4.md, section 8).

1. The plan's document is built with a step cache, so a rebuild reuses
   every step before the one that changed.
2. A step refused (any :class:`~forge_occ.errors.OccError`: OpenCascade
   raised, the solid is invalid, an after-check failed, a reference matched
   outside its condition) names the planned item it was written for. That
   item's next construction whose proof holds is tried. So does a join or
   cut of the part that leaves it more than one solid: the part is one
   solid all the way, and more is OpenCascade misreading the step (a hole's
   plug kept beside the part: held-out seed 10,517). So does a planned
   item's cut of the part that removes nothing of it: the solver places every
   cut into material.
3. When it has none left, the earlier items whose boxes meet the refused
   item's are tried, latest first, each through its own constructions, with
   the refused item's tried again from its first after each: a refusal can
   be caused by how an earlier item was made (a union whose faces a later
   fillet can't run over). The search is bounded (each earlier item's
   constructions once; at most :data:`MOST` builds in all) and
   deterministic.
4. When it runs out, the refused item is the gap, with every refusal met.

Every refusal is recorded, so a construction OpenCascade often refuses is
seen. The constructions themselves, and the proofs that each makes what the
first makes, are the compiler's (:mod:`forge_plan`); nothing here changes a
shape.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Container, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from forge_plan import Gap, Plan
from forge_plan.errors import PlanError
from forge_plan.items.plan import PLAN

from .aftercheck import hairs
from .apart import clear_of, split_refusal
from .backend import BuildResult, OccBackend
from .cache import StepCache
from .errors import AfterCheckError, OccError
from .make import FORGIVEN
from .occt import solids
from .products import SolidProduct

__all__ = ["MOST", "OTHERS", "PlannedBuild", "Refusal", "build_plan", "other_builds"]

#: The most builds one plan is given, and the longest it is tried for (s): a boolean can take a minute a try (a fuzz's
#: four holes crossing at a ball's middle, their rims rounded: an hour and more, and no end).
MOST, LONGEST = 64, 900.0
#: The most builds made other ways of a part its judge held.
OTHERS = 8


@dataclass(frozen=True)
class Refusal:
    """One construction OpenCascade refused: the planned item, the construction, the step, and why."""

    item: str
    construction: str
    step: str
    error: dict[str, Any]
    #: Every item's choice in the build it was refused in.
    choice: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class PlannedBuild:
    """What building a plan came to: the part (or None), each item's construction, every refusal, and the gap."""

    result: BuildResult | None
    choice: Mapping[str, int]
    refusals: tuple[Refusal, ...]
    gap: Gap | None
    builds: int
    #: Each planned item's chosen construction, by name.
    made_by: Mapping[str, str] = field(default_factory=dict)
    #: The gap this is but for the judge: the first item made by a way whose proof doesn't hold (5.13), every way whose
    #: proof does refused. Its judge passing it, there is none; holding it, that is what the run ends with.
    unproven: Gap | None = None
    #: For one its judge held, the ways it was then built that left it in pieces (:func:`other_builds`): the planned item
    #: made another way, and every item's choice.
    parted: tuple[tuple[str, Mapping[str, int]], ...] = ()
    #: Whether it is made with warnings only a last resort takes (:data:`~forge_occ.make.FORGIVEN`).
    forgiving: bool = False
    #: Why the part as drafted comes apart, where that was asked while it was built (``apart`` of :func:`build_plan`).
    apart: Any = None


def _asked(made: Mapping[str, Any], whole: Collection[str], joins: Mapping[str, Sequence[str]],
           cuts: Collection[str]) -> Callable[[str], None]:  # fmt: skip
    """What each step of the part made so far is asked once made (``made``, by step): that it is one solid (``whole``);
    that it joins by more than a hair (``joins``, with what went into each); that it takes something of the part off
    (``cuts``). A step that fails is refused there and then, whatever OpenCascade would refuse after it."""

    def asked(step: str) -> None:
        if step in whole:
            _one_solid(made, step)
        if step in joins:
            _joined(made, step, joins[step])
        if step in cuts:
            _cut_removed(made, step)

    return asked


def _joined(made: Mapping[str, Any], step: str, inputs: Sequence[str]) -> None:
    """A planned join leaves the part one solid by what it shares with its tools, not by a hair: a ball only touching a
    plate at a point came out of OpenCascade's union as one solid with it, a ring of two edges 3e-5 mm long between
    them, every check passing. Asked where the union has edges so short and what went into it hadn't."""
    all_made = [made.get(i) for i in (step, *inputs)]
    if not all(isinstance(product, SolidProduct) for product in all_made):
        return
    whole, part, *tools = (product.shape for product in all_made if isinstance(product, SolidProduct))
    if hairs(whole) <= sum(hairs(shape) for shape in (part, *tools)):
        return
    if any(clear_of(part, tool) is not None for tool in tools):
        raise AfterCheckError("the part made so far is one solid after it by a hair alone: what it joins only touches",
                              step=step, solids=2)  # fmt: skip


def _one_solid(made: Mapping[str, Any], step: str) -> None:
    """The part made so far is one solid after a join or cut of it (V2-stage4.md, 8): refused where it isn't.

    Either OpenCascade misread the step, or the step cut the part apart (a cut taking a standing item off the part:
    generated part 5468, two holes through a dome's middle and out round a boss on its flat face). Both are said;
    which it was, where every way to make the item is refused so, is :func:`forge_occ.apart.comes_apart`'s to tell.
    """
    product = made.get(step)
    if not isinstance(product, SolidProduct):
        return
    found = len(solids(product.shape))
    if found != 1:
        raise AfterCheckError(
            f"the part made so far is {found} solids after it, not one: the step cut it apart, or OpenCascade "
            "misread it",
            step=step,
            solids=found,
        )


def _cut_removed(made: Mapping[str, Any], step: str) -> None:
    """A planned cut's step that takes it from the part made so far (a hole's, a pocket's, a slot's) removes some of it:
    refused where it removes nothing.

    The solver places every cut into material, so its tool meets the part; OpenCascade's cut leaving the part as it was
    is OpenCascade misreading the step (a fuzz of 4b.0c's newest parts, its part 136: a hole right through a boss's far
    face on a hollowed cone, its end touching the hollow at its rim, removed nothing), and the item's next construction
    is tried (its tool carried past its far end into the hollow's air, 5.2). A tool that misses the body is a step's
    note, not a kernel fault (V2-stage3.md, 4): of a planned item's cut, it is a refusal.
    """
    product = made.get(step)
    if isinstance(product, SolidProduct) and any(note.startswith("removed nothing") for note in product.notes):
        raise AfterCheckError(
            "the cut removed nothing from the part made so far, where its tool meets it: OpenCascade misread it",
            step=step,
        )


class _Search:
    def __init__(self, plan: Plan, cache: StepCache, most: int, apart: Callable[[PlannedBuild], Any] | None = None) -> None:
        self.plan = plan
        self.cache = cache
        self.most = most
        self.builds = 0
        self.refusals: list[Refusal] = []
        #: What refused each build, by how every item was made in it and what was asked of it.
        self.refused: dict[tuple[frozenset[tuple[str, int]], bool, bool], Refusal] = {}
        self.backend = OccBackend()
        #: The last resorts tried already, each once with what else was chosen then; and which they were.
        self.tried: set[tuple[str, int, tuple[tuple[str, int], ...]]] = set()
        self.resorted: set[tuple[str, int]] = set()
        #: The items a last resort got past, only to be refused at a later one: each with the choices before it. Where
        #: nothing makes the later one so, their next last resorts are tried.
        self.passed: list[tuple[Mapping[str, int], str]] = []
        self.until = time.monotonic() + LONGEST
        #: Whether the part as drafted comes apart, and the items it was asked of.
        self.apart, self.asked = apart, set[str]()
        #: The gap there is but for the judge, where every way to make an item was warned of and one is taken all the same.
        self.forgiven: Gap | None = None
        #: Whether the part is asked to be one solid at its end alone, not after each step (:meth:`run`).
        self.at_the_end = False

    def spent(self) -> bool:
        """Whether it has been given its builds, or its time."""
        return self.builds >= self.most or time.monotonic() > self.until

    def build(self, choice: Mapping[str, int]) -> tuple[BuildResult | None, str | None]:
        """The part with ``choice``, or None and the planned item refused: the first whose step fails, or leaves the part
        made so far in pieces (:func:`_asked`), whatever OpenCascade would refuse after it (a ball a pocket cuts right
        through, held loosely by the holes across it: 64 builds, seven minutes, each refused at the holes and none at the
        pocket: V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-fifth part)."""
        written = self.plan.written(choice)
        parts = written.chain.parts
        joins = {step.id: step.inputs for step in written.document.steps("part") if step.op == "union" and step.id in parts}
        cuts = {step for step, key in written.owners.items() if step in parts and PLAN[self.plan.planned(key).kind].taken}
        made: dict[str, Any] = {}
        self.builds += 1
        same = (frozenset(written.made.items()), self.at_the_end, self.forgiven is not None)
        if (before := self.refused.get(same)) is not None:  # each item made as in a build refused already: refused as it was
            self.refusals.append(replace(before, choice=dict(choice)))
            return None, before.item
        try:
            return self.backend.build(written.document, "part", cache=self.cache, kept=made,
                                      asked=_asked(made, parts[-1:] if self.at_the_end else parts, joins, cuts),
                                      forgiving=self.forgiven is not None), None  # fmt: skip
        except OccError as error:
            step = str(error.detail.get("step", ""))
            key = written.owners.get(step)
            if key is None:  # a step no item owns: the plan's own fault
                raise
            name = written.made_by[key]
            self.refusals.append(Refusal(key, name, step, error.as_dict(), dict(choice)))
            self.refused[same] = self.refusals[-1]
            return None, key

    def run(self) -> PlannedBuild:
        choice: dict[str, int] = {}
        in_pieces: tuple[dict[str, int], str, int] | None = None
        result, refused = self.build(choice)
        while result is None:
            assert refused is not None
            following = self.plan.next_choice(choice, refused)
            if following is not None:
                if self.spent():
                    break
                choice = {**choice, refused: following}
                result, refused = self.build(choice)
                continue
            told = self.in_pieces(choice, refused)
            if told is not None:
                return told
            found = self.search(choice, refused)
            if found is None and not self.spent():
                found = self.last_resort(choice, refused) or self.back(choice, refused)
            while found is None and self.passed and not self.spent():
                before, earlier = self.passed.pop()
                found = self.last_resort(before, earlier)
            if found is None and in_pieces is None and not self.spent() and self.split(refused):
                # Every way to make it left the part made so far in pieces: what is made after it may join them again (a
                # cut right across a disc, a boss standing over it on both sides: a fuzz's slot). The part is one solid
                # at the end; what its steps make on the way there is its own.
                in_pieces = choice, refused, len(self.refusals)
                self.at_the_end = True
                result, later = self.build(choice)
                if result is not None or (later != refused and not split_refusal(self.refusals[-1].error)):
                    refused = later  # none, or one refused for a reason of its own: by its other ways
                    continue
            if found is None and self.forgiven is None and not self.spent() and self.warned(refused):
                # Every way to make it warned of: its first, taken all the same. What it makes is the judge's to pass.
                self.forgiven = Gap(self.plan.planned(refused).item,
                                    "OpenCascade warned of every way to make it, and the judge holds what it makes")  # fmt: skip
                choice = {k: v for k, v in choice.items() if k != refused}
                result, refused = self.build(choice)
                continue
            if found is None and self.forgiven is None and not self.spent():
                found = self.each_alone(refused)
            if found is None:
                break
            result, choice, refused = found
        if result is not None:
            return self.done(result, choice, None)
        if in_pieces is not None:
            choice, refused, kept = in_pieces
            del self.refusals[kept:]  # what refused it so is no way of its own
        elif self.spent():
            return self.out_of_builds(choice)
        assert refused is not None
        return self.done(None, choice, self.gap_of(refused))

    def in_pieces(self, choice: Mapping[str, int], refused: str) -> PlannedBuild | None:
        """The end of it, where every way to make the refused item left the part in pieces and the part as drafted comes
        apart (asked once an item): no other way to make those before it joins them (a fuzz's four cuts through a ball
        16 mm across, then six holes 6 mm wide, right through: 64 builds, 200 s, each of them two solids)."""
        others = {k: v for k, v in choice.items() if k != refused}
        mine = [r for r in self.refusals if r.item == refused and {k: v for k, v in r.choice.items() if k != refused} == others]
        if (self.apart is None or self.at_the_end or refused in self.asked or not mine
                or not all(split_refusal(r.error) for r in mine)):  # fmt: skip
            return None
        self.asked.add(refused)
        built = self.done(None, choice, self.gap_of(refused))
        told = self.apart(built)
        return None if told is None else replace(built, apart=told)

    def gap_of(self, refused: str) -> Gap:
        """The gap a refused item leaves, every way to make it refused: why the last was."""
        why = self.refusals[-1].error.get("message", "OpenCascade refused it")
        return Gap(self.plan.planned(refused).item, f"OpenCascade refused every way to make it: {why}")

    def warned(self, refused: str) -> bool:
        """Whether every way tried to make an item was refused for a warning a last resort takes."""
        mine = [r.error for r in self.refusals if r.item == refused]
        return bool(mine) and all(
            (warnings := error.get("detail", {}).get("warnings")) and FORGIVEN.issuperset(warnings) for error in mine)

    def each_alone(self, refused: str) -> tuple[BuildResult | None, dict[str, int], str | None] | None:
        """A rounding refused every way to make it, its edges made each alone (:func:`~forge_occ.make.round_edges`) in the
        ways that were refused where they may be: the first of them made, or refused at an item after it. What it makes is
        the judge's to pass."""
        ways = [r.choice for r in self.refusals if r.item == refused and r.error.get("detail", {}).get("alone")]
        self.forgiven = Gap(self.plan.planned(refused).item,
                            "OpenCascade made nothing sound of its edges together, and the judge holds each made alone")  # fmt: skip
        for choice in ways:
            if self.spent():
                break
            result, failed = self.build(choice)
            if result is not None or failed != refused:
                return result, dict(choice), failed
        self.forgiven = None
        return None

    def split(self, refused: str) -> bool:
        """Whether every way tried to make an item left the part made so far in pieces."""
        mine = [r for r in self.refusals if r.item == refused]
        return bool(mine) and all(split_refusal(r.error) for r in mine)

    def last_resort(
        self, choice: Mapping[str, int], refused: str
    ) -> tuple[BuildResult | None, dict[str, int], str | None] | None:
        """The refused item by a construction whose proof doesn't hold here (5.13), every way whose proof does refused:
        built, or refused at a later item, it is handed back; what it makes is the judge's alone to pass. Each is tried
        once; one refused so at an item before it (a block's bottom edges, its upright ones rounded early on its own
        tool), with that one by its last such way too."""
        with_these = tuple(sorted((k, v) for k, v in choice.items() if k != refused))
        for index in _ways(self.plan, choice, refused, last=True):
            if (refused, index, with_these) in self.tried:
                continue
            self.tried.add((refused, index, with_these))
            self.resorted.add((refused, index))
            attempt = {**choice, refused: index}
            again = {refused}
            while not self.spent():
                try:
                    result, failed = self.build(attempt)
                except PlanError:  # nothing says it can be written here (an edge it names not made by then)
                    break
                if result is not None:
                    return result, attempt, None
                if failed is None or failed in again:
                    break
                # Made after it, in the order they are made this way (one made sooner goes before items planned first).
                order = list(self.plan.written(attempt).made)
                if order.index(failed) > order.index(refused):
                    self.passed.append((dict(choice), refused))
                    return None, attempt, failed
                ways = _ways(self.plan, attempt, failed, last=True)
                if not ways:
                    break
                again.add(failed)
                attempt = {**attempt, failed: ways[-1]}
        return None

    def back(self, choice: Mapping[str, int], refused: str) -> tuple[BuildResult | None, dict[str, int], str | None] | None:
        """Every way to make the refused item refused, with an item planned after it made some other way than its first,
        before it (a post's upright edges bevelled on its own tool, and then its top, planned first, which has nothing
        left to end on): that one by its next way, or its last ones, and what comes of it; its last ones with the rest as
        they were when it was first refused, too (its joint with a ball, rounded on the ball as it was, and on the ball
        turned another way not). None where none is so."""
        keys = [planned.key for planned in self.plan.items]
        at = keys.index(refused)
        for key in reversed([key for key in keys[at + 1:] if key in choice]):
            others = {k: v for k, v in choice.items() if k not in (key, refused)}
            following = next((i for i in _ways(self.plan, {**others, key: choice[key]}, key) if i > choice[key]), None)
            if following is None:
                first = next((r.choice for r in self.refusals if r.item == key), {})
                for rest in (others, {k: v for k, v in first.items() if k not in (key, refused)}):
                    found = self.last_resort(rest, key)
                    if found is not None:
                        return found
                continue
            if self.spent():
                return None
            attempt = {**others, key: following}
            try:
                result, failed = self.build(attempt)
            except PlanError:
                continue
            return result, attempt, failed
        return None

    def out_of_builds(self, choice: Mapping[str, int]) -> PlannedBuild:
        last = self.refusals[-1]
        gap = Gap(
            self.plan.planned(last.item).item,
            f"no construction built within {self.most} builds" if self.builds >= self.most
            else f"no construction built within {LONGEST:g} s",
        )
        return self.done(None, choice, gap)

    def search(
        self, choice: dict[str, int], refused: str
    ) -> tuple[BuildResult | None, dict[str, int], str | None] | None:
        """Earlier items meeting the refused one, latest first, through their constructions, the refused one's again after each.

        A build refused at an item later than ``refused`` has got past it:
        it is handed back to the main loop with the item refused. None where
        every combination is refused at ``refused`` or before it, or the
        builds run out.
        """
        keys = [planned.key for planned in self.plan.items]
        at = keys.index(refused)
        boxes = self.plan.written(choice).chain.boxes
        mine = boxes.get(refused, [])
        meeting = [
            key
            for key in keys[:at]
            if any(a.meets(b, by=1e-6) for a in boxes.get(key, []) for b in mine)
        ]
        for earlier in reversed(meeting):
            base = {k: v for k, v in choice.items() if k != refused}
            holding = _ways(self.plan, base, earlier)
            current = base.get(earlier, holding[0] if holding else -1)
            for alternative in holding:
                if alternative == current:
                    continue
                fits = self.fitting({**base, earlier: alternative}, earlier, refused)
                if fits is None:
                    continue
                tried, ways = fits
                for again in ways:
                    if self.spent():
                        return None
                    attempt = {**tried, refused: again}
                    try:
                        result, failed = self.build(attempt)
                    except PlanError:  # another's way's proof, made ready before it, fails with this one's
                        continue
                    if result is not None:
                        return result, attempt, None
                    if failed is not None and keys.index(failed) > at:
                        return None, attempt, failed
        return None

    def fitting(self, choice: dict[str, int], changed: str, refused: str) -> tuple[dict[str, int], list[int]] | None:
        """``choice``, an earlier item's way ``changed`` in it, and the refused item's ways whose proof holds then. An
        item between them whose own way's proof fails there (a fuzz's block on a ball made another way, which only the
        ball as it was asked for) is made by its first that holds again. None where the plan can't be written so."""
        while True:
            try:
                return choice, self.plan.applying(choice, refused)
            except PlanError as error:
                lost = [key for key in choice if key != changed and self.plan.planned(key).item == error.item]
                if not lost:
                    return None
                choice = {key: index for key, index in choice.items() if key not in lost}

    def writable(self, choice: dict[str, int], changed: str) -> dict[str, int] | None:
        """``choice``, an item's way ``changed`` in it, as it can be written: an item whose own way's proof fails so (a
        fuzz's hole in a ball, carried into the air of what stood by it, that made before it no more) made by its first
        that holds instead. None where the plan can't be written so."""
        while True:
            try:
                self.plan.written(choice)
                return choice
            except PlanError as error:
                lost = [key for key in choice if key != changed and self.plan.planned(key).item == error.item]
                if not lost:
                    return None
                choice = {key: index for key, index in choice.items() if key not in lost}

    def done(
        self, result: BuildResult | None, choice: Mapping[str, int], gap: Gap | None
    ) -> PlannedBuild:
        written = self.plan.written(choice)
        unproven = None if result is None or not self.resorted else self.unproven(choice, written.chain.unproven)
        if result is not None and unproven is None:
            unproven = self.forgiven
        return PlannedBuild(
            result, dict(choice), tuple(self.refusals), gap, self.builds, dict(written.made_by), unproven,
            forgiving=self.forgiven is not None,
        )  # fmt: skip

    def unproven(self, choice: Mapping[str, int], unproven: Container[str]) -> Gap | None:
        """The first item made by a way whose proof doesn't hold (``unproven``: those, as the part was made), every way
        whose proof does refused; None if none is."""
        for planned in self.plan.items:
            if planned.key in unproven and (planned.key, choice.get(planned.key)) in self.resorted:
                why = next((r.error.get("message", "") for r in self.refusals if r.item == planned.key), "")
                return Gap(planned.item, "OpenCascade refused every way to make it that is surely the definition's "
                                         f"({why or 'refused'}), and the judge holds what it makes another way")  # fmt: skip
        return None


def build_plan(
    plan: Plan, *, cache: StepCache | None = None, most: int = MOST, apart: Callable[[PlannedBuild], Any] | None = None
) -> PlannedBuild:
    """Build a plan, each item's constructions tried in order where OpenCascade refuses one (section 8).

    A plan with gaps of its own (a region, an item with no construction) is
    built without them, for the preview, and its first gap is the build's:
    the run ends UNABLE for it whatever was built.

    ``apart``: whether the part as drafted comes apart (:mod:`forge_occ.apart`), of a build refused at an item every way
    of which left it in pieces: asked before the items made before it are tried other ways, and where it says so, that
    is the end of it (:attr:`PlannedBuild.apart`).
    """
    if most < 1:
        raise ValueError("a plan is given one build at least")
    if not plan.items:
        return PlannedBuild(
            None,
            {},
            (),
            plan.gaps[0] if plan.gaps else Gap("", "the spec makes nothing"),
            0,
        )
    found = _Search(plan, StepCache() if cache is None else cache, most, apart).run()
    if plan.gaps and found.gap is None:
        return PlannedBuild(
            found.result,
            found.choice,
            found.refusals,
            plan.gaps[0],
            found.builds,
            found.made_by,
            found.unproven,
        )
    return found


def other_builds(
    plan: Plan, built: PlannedBuild, first: Sequence[str] = (), *, cache: StepCache | None = None, most: int = OTHERS,
    parted: list[tuple[str, Mapping[str, int]]] | None = None,
) -> Iterator[PlannedBuild]:
    """The part built other ways, for one built and then held by its judge (docs/V2-stage4.md, 8): one item at a time
    made by another of its constructions whose proof holds, the rest as they were; the items of ``first`` before the
    others, those latest first; before them all, an item made by a way whose proof doesn't hold (5.13), every way whose
    proof does refused, by its next such ways. Refused builds are passed over (those that left the part in pieces noted
    in ``parted``), none refused already is made again, and at most ``most`` ways are built.

    What comes after an item made another way is made by its own first way, which may do on this one, and, refused so,
    as it was made (a rib's upright edges, only made on a rib whose joint isn't rounded yet: every other way to make
    the rib was refused at them, a fuzz's: V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-fifth part).

    OpenCascade can misread a step silently: the part it makes is valid, one
    solid, and not the spec's (a fuzz's three holes through a ball, crossing
    at its centre: two corners 8e-6 mm beside the one where they all meet).
    Each construction's proof says it makes the same part, so whichever its
    judge passes is the part; which, only the judge can say.
    """
    search = _Search(plan, StepCache() if cache is None else cache, 2 * most)
    search.forgiven = built.unproven if built.forgiving else None
    written = plan.written(built.choice)
    made = written.made
    try:
        for step in written.chain.parts:
            _one_solid({} if built.result is None else built.result.products, step)
    except AfterCheckError:
        search.at_the_end = True  # joined again after a step that left it in pieces: this one was asked so too
    keys = [planned.key for planned in plan.items]
    unproven = [key for key in keys if built.unproven is not None and plan.planned(key).item == built.unproven.item]
    asked = [key for item in first for key in keys if plan.planned(key).item == item and key not in unproven]
    groups = [unproven, list(dict.fromkeys(asked)), [k for k in reversed(keys) if k not in asked and k not in unproven]]
    known = [_whole(plan, refusal.choice) for refusal in built.refusals]
    ways = 0
    for key, index in _other_ways(plan, made, groups):
        if ways >= most:
            return
        before = {k: made[k] for k in keys[: keys.index(key)]}
        # What comes after it, by its own first way where the one it was made by doesn't hold on this one.
        choice = search.writable({**before, key: index}, key)
        result, refused = None, None
        if choice is not None and _whole(plan, choice) not in known:
            ways += 1
            result, refused = search.build(choice)
        if result is None and refused != key:
            whole = search.writable({**made, key: index}, key)
            if whole is not None and _whole(plan, whole) not in (*known, None if choice is None else _whole(plan, choice)):
                ways += refused is None
                choice = whole
                result, refused = search.build(choice)
        if choice is None or (result is None and refused is None):
            continue
        if result is not None:
            found = search.done(result, choice, None)
            yield replace(found, refusals=(*built.refusals, *found.refusals), builds=built.builds + search.builds)
        elif parted is not None and split_refusal(search.refusals[-1].error):
            parted.append((key, choice))


def _ways(plan: Plan, choice: Mapping[str, int], key: str, last: bool = False) -> list[int]:
    """The ways to make a planned item whose proof holds on the part made so far with ``choice`` (``last``: the last ways,
    whose doesn't). One made before it whose own way fails without it (a rib's top rounded of its tool alone, its upright
    edges bevelled before it only as they were first made: the table's 509099) is made by its first that holds."""
    if last:
        choice = {k: v for k, v in choice.items() if k != key}
    while True:
        try:
            return plan.last_ways(choice, key) if last else plan.applying(choice, key)
        except PlanError as error:
            held = {k: v for k, v in choice.items() if plan.planned(k).item != error.item}
            if len(held) == len(choice):
                return []
            choice = held


def _whole(plan: Plan, choice: Mapping[str, int]) -> dict[str, int] | None:
    """The way every item is made with ``choice``; None where the plan can't be written so."""
    try:
        return dict(plan.written(choice).made)
    except PlanError:
        return None


def _other_ways(plan: Plan, made: Mapping[str, int], groups: Sequence[Sequence[str]]) -> Iterator[tuple[str, int]]:
    """Each planned item and another way to make it than it was ``made`` by, a group of them after another; in each,
    every one's first other way before any's second: a ball's four ways to turn its seam aren't all tried before the
    rounding beside it is made another way (a fuzz's posts bevelled beside letters: V2-stage4b-0c.md 3.5, revision 28,
    step 4's eighty-third part). An item's ways whose proof holds go first, then those the judge alone can pass (5.13)."""
    keys = [planned.key for planned in plan.items]
    for group in groups:
        ways = []
        for key in group:
            before = {k: made[k] for k in keys[: keys.index(key)]}
            ways.append([i for i in (*_ways(plan, before, key), *_ways(plan, before, key, last=True)) if i != made[key]])
        for turn in range(max(map(len, ways), default=0)):
            yield from ((key, mine[turn]) for key, mine in zip(group, ways, strict=True) if turn < len(mine))

"""V2: what every rule a rounding could name its edges by comes to, on the built part and on the spec's own shape
(edges.md, "Edges by a rule"; V2-stage4b-0d2.md 4).

The preview finds a rule's edges on the part it builds (:mod:`forge_occ.ruled`), the judge on the shape the spec's
definitions make (:mod:`forge_checks.ruled`), in ways that share nothing. Of a part with any roundings, or none, every
item, every face, every loop of a face, every two items and every axis is a rule: here each is asked of both, and each
edge that one comes to and the other doesn't is said.

    python tests/v2_rules.py --from 0 --to 200     the fuzz's parts, but for their own rules (as first built)

What neither tells is left out: where roundings meet or a thread's groove runs (known only within limits), and near
letters, whose own edges are no rule's.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "packages")]

import numpy as np  # noqa: E402
from forge_checks import ruled as judges  # noqa: E402
from forge_checks.euler import NotToldError, _Outline  # noqa: E402
from forge_spec.draft import EdgeRule, Item, On  # noqa: E402
from forge_spec.schema import KINDS  # noqa: E402

#: How near an edge of the one a place on the other's lies (mm).
_AT = 2e-4
#: How near letters an edge isn't asked of (mm); and how short one isn't asked of either: where three surfaces all but
#: meet at a corner, what is there is finer than a part is held to.
_BY, _SHORT = 0.05, 1e-3


@dataclass
class Compared:
    """How many rules were asked, how many came to an edge, and what differs, in words."""

    rules: int
    some: int
    differ: list[str]


def rules(items: Mapping[str, Item]) -> Iterator[EdgeRule]:
    """Every rule of one narrowing."""
    fine = [i for i in items.values() if KINDS[i.kind].ruled_edges]
    yield EdgeRule("any")
    for axis in "xyz":
        yield EdgeRule("any", along=axis)
    for item in fine:
        yield EdgeRule("any", of=(item.id,))
        for face in KINDS[item.kind].faces:
            yield EdgeRule("any", round=On(item.id, face))
            if face[0] in "+-" or face == "bottom" or face.startswith(("inner +", "inner -")):
                yield EdgeRule("any", round=On(item.id, face), loop="outer")
                yield EdgeRule("any", round=On(item.id, face), loop="inner")
    for a, b in itertools.combinations(fine, 2):
        yield EdgeRule("any", between=(a.id, b.id))


def compared(items: Mapping[str, Item], placed: Any, steps: Sequence[Any], shape: Any, names: Any, plan: Any, chain: Any,
             faces: Any) -> Compared:  # fmt: skip
    """Every rule asked of a built part (``faces``, its items' as the solver has them) and of the judge's shape of its spec. Raises NotToldError where the judge's edges
    aren't told at all."""
    from forge_occ import ruled as builts

    judged = judges.Shape.of(steps, items, placed)
    edges, every = judged.edges, builts._edges(shape, names, plan, chain, items, faces)
    lettered = {i.id for i in items.values() if not KINDS[i.kind].ruled_edges}
    near = _Near(judged, every, lettered)
    pairs, differ = near.pairs()
    some = asked = 0
    for rule in rules(items):
        asked += 1
        try:
            met = [e for e in every if e.turn in ("outside", "inside") and not (e.by[0] | e.by[1]) & lettered and builts._meets(e, rule)]
            on = {id(e) for e in builts._smoothly_on(every, met)}
            built: set[int] | None = {n for n, e in enumerate(every) if id(e) in on}
        except builts.CannotNameError:
            built = None
        try:
            mine: set[int] | None = set(judged.edges_by(rule, 0.0).mine)
        except NotToldError:
            continue
        except judges.OtherEdgeError:
            mine = None
        said = " ".join(f"{k}={v.item + ' ' + v.face if isinstance(v, On) else v}" for k, v in vars(rule).items() if v and k != "every")
        if built is None or mine is None:
            if built or mine:
                differ.append(f"{said}: {'the judge' if built is None else 'the built part'} alone comes to some")
            continue
        some += bool(built)
        if judged.edges_by(rule, 0.0).all is not edges or near.loose(mine, built):
            continue
        for k, n in pairs:
            if near.loose_mine[k] or near.loose_built[n]:
                continue
            if (k in mine) != (n in built) and "smooth" not in (edges.edges[k].turn, every[n].turn):
                p = edges.edges[k].points[0].round(3).tolist()
                differ.append(f"{said}: {'the judge' if k in mine else 'the built part'} alone comes to the edge from {p} of "
                              f"{' and '.join('/'.join(sorted(by)) for by in every[n].by)}")  # fmt: skip
                break
    return Compared(asked, some, differ)


class _Near:
    """Which edges of the judge's shape are which of the built part's."""

    def __init__(self, judged: judges.Shape, every: Sequence[Any], lettered: set[str]) -> None:
        self.judged, self.edges, self.every, self.lettered = judged, judged.edges.edges, every, lettered
        self.middles = np.array([e.points[len(e.points) // 2] if len(e.points) > 2 else e.points.mean(axis=0) for e in self.edges], dtype=np.float64).reshape(-1, 3)
        ends = [(e.curve.FirstParameter(), e.curve.LastParameter()) for e in every]
        built = [e.curve.Value((a + b) / 2) for e, (a, b) in zip(every, ends, strict=True)]
        self.built = np.array([(p.X(), p.Y(), p.Z()) for p in built], dtype=np.float64).reshape(-1, 3)  # (a ball has no edge)
        plain = np.array([not any(isinstance(judged.edges.sides[n], _Outline) for n in e.faces) for e in self.edges], dtype=bool)
        short = np.array([float(np.ptp(e.points, axis=0).max()) < _SHORT for e in self.edges], dtype=bool)
        self.loose_mine = judged.bounded(self.middles) | self._lettered(self.middles) | short | ~plain
        firsts = np.array([(p.X(), p.Y(), p.Z()) for p in (e.curve.Value(a) for e, (a, _) in zip(every, ends, strict=True))], dtype=np.float64).reshape(-1, 3)
        lasts = np.array([(p.X(), p.Y(), p.Z()) for p in (e.curve.Value(b) for e, (_, b) in zip(every, ends, strict=True))], dtype=np.float64).reshape(-1, 3)
        small = np.maximum(np.abs(firsts - self.built), np.abs(lasts - self.built)).max(axis=1) < _SHORT / 2
        self.loose_built = judged.bounded(self.built) | self._lettered(self.built) | small

    def _lettered(self, places: Any) -> Any:
        return np.array([judges._comes_by(p[None], self.judged.lettered, _BY) for p in places], dtype=bool)

    def loose(self, mine: set[int], built: set[int]) -> bool:
        """Whether any of some edges is where what is there isn't told."""
        return bool(self.loose_mine[sorted(mine)].any() or self.loose_built[sorted(built)].any())

    def _far(self, n: int, place: Any) -> float:
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.gp import gp_Pnt

        vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*(float(x) for x in place))).Vertex()
        return float(BRepExtrema_DistShapeShape(self.every[n].edge, vertex).Value())

    def pairs(self) -> tuple[list[tuple[int, int]], list[str]]:
        """Each pair, and each edge the other hasn't, or turning the other way there."""
        found: set[tuple[int, int]] = set()
        differ = []
        for k, edge in enumerate(self.edges):
            on = [n for n in range(len(self.every)) if self._far(n, self.middles[k]) < _AT]
            found |= {(k, n) for n in on}
            if not on and edge.turn != "smooth" and not self.loose_mine[k]:
                differ.append(f"only the judge has the {edge.turn} edge by {self.middles[k].round(3).tolist()}")
        for n, one in enumerate(self.every):
            p, held = self.built[n], False
            for k, edge in enumerate(self.edges):
                q = np.concatenate([edge.points, edge.points[:1]]) if edge.closed else edge.points
                a, along = q[:-1], q[1:] - q[:-1]
                long = np.maximum((along * along).sum(axis=1), 1e-30)
                t = np.clip(((p - a) * along).sum(axis=1) / long, 0.0, 1.0)
                off = np.sqrt(((a + t[:, None] * along - p) ** 2).sum(axis=1))
                i = int(off.argmin())
                # Off a chord by as much as it turns from the ones beside it lets it be (a tight bend told by few points).
                beside = [along[j % len(a)] for j in (i - 1, i + 1) if edge.closed or 0 <= j < len(a)]
                turns = [abs(math.atan2(float(np.linalg.norm(np.cross(along[i], b))), float(along[i] @ b))) for b in beside]
                bend = max(0.05, min(0.5 * math.tan(min(max(turns, default=0.0), 1.5) / 2), 0.2))
                if off[i] > _AT + bend * float(np.sqrt(long[i])):
                    continue
                held = True  # (off its chord by no more than the curve can be)
                if self._far(n, q[i]) < _AT and self._far(n, q[i + 1]) < _AT:
                    found.add((k, n))
            if not held and one.turn in ("outside", "inside") and not self.loose_built[n] and not (one.by[0] | one.by[1]) & self.lettered:
                differ.append(f"only the built part has the {one.turn} edge by {p.round(3).tolist()}")
        # (One that turns as it does there is it: another only touches it, a round's edge 0.00002 mm from a ball's foot.)
        alike = {k for k, n in found if self.edges[k].turn == self.every[n].turn and self._far(n, self.middles[k]) < _AT}
        differ += [f"the judge's {self.edges[k].turn} edge by {self.middles[k].round(3).tolist()} turns {self.every[n].turn} on the built part"
                   for k, n in sorted(found) if k not in alike and self.edges[k].turn != self.every[n].turn and not self.loose_mine[k] and not self.loose_built[n]]  # fmt: skip
        return sorted(found), differ


def of_draft(items: list[dict[str, Any]], again: bool = True) -> Compared | str:
    """A draft's part, built and judged as asked, not turned: every rule asked of both; or why there is none. ``again``:
    one held as first built is built its other ways."""
    import v2_fuzz
    from forge_checks.judge import Judge
    from forge_checks.oracle import OracleError
    from forge_checks.place import PlaceError
    from forge_checks.view import ViewProxy
    from forge_cli.again import judged_again
    from forge_occ.planned import build_plan
    from forge_occ.resolve import resolve_draft
    from forge_occ.view import BrepView
    from forge_plan import plan
    from forge_spec.checks import check_draft
    from forge_spec.lock import lock
    from forge_spec.placement import solve

    upright = [{k: v for k, v in item.items() if k != "orientation"} for item in items]
    brief, given = v2_fuzz.draft_of(upright)
    report = check_draft(brief, resolve_draft(given).draft, strict=False)
    if report.problems:
        return f"said: {report.problems[0].message}"
    confirmed = lock(report, brief, by="draft", strict=False)
    planned = plan(confirmed)
    try:
        judge = Judge.of(confirmed.spec)
        built = build_plan(planned)
        if built.gap is not None or built.result is None:
            return "not built"
        judged = judge.view(ViewProxy(BrepView(built.result.shape)), "B-rep", 2026)
        if again:
            built, judged, _ = judged_again(planned, built, judge, judged, 2026)
        if not judged.passed or built.result is None:
            return "held"
        return compared({i.id: i for i in confirmed.spec.items}, judge.placed, judge.part.steps, built.result.shape,
                        built.result.names, planned, planned.written(built.choice).chain, solve(confirmed.spec).faces)  # fmt: skip
    except (OracleError, PlaceError, NotToldError) as why:
        return f"not told: {why}"


def main() -> int:
    import v2_fuzz

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", type=int, default=0, dest="first")
    parser.add_argument("--to", type=int, default=100, dest="last")
    asked = parser.parse_args()
    ends: Counter[str] = Counter()
    for seed in range(asked.first, asked.last):
        found = of_draft([i for i in v2_fuzz.draw(seed) if "every" not in (i.get("edges") or {})], again=False)
        if isinstance(found, str):
            ends[found.partition(":")[0]] += 1
            print(seed, found[:200], flush=True)
            continue
        ends["differ" if found.differ else "the same"] += 1
        for one in found.differ[:6]:
            print(seed, "DIFFER", one, flush=True)
    print(dict(ends))
    return 1 if ends["differ"] else 0


if __name__ == "__main__":
    sys.exit(main())

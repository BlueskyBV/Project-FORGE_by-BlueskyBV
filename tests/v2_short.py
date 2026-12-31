"""Short drafts for tests: items written in a few words, every value assumed, a brief made to name each
(:func:`v2_fuzz.draft_of`).

>>> plate = item("p", "block", length=20, width=20, height=5)
>>> bore = item("h", "hole", on=("p", "+z"), diameter=4, depth=THROUGH, place={"u": 3})
>>> said([plate, bore])
[]
"""

from __future__ import annotations

from typing import Any

import v2_fuzz

SO = {"assumed": "so"}
THROUGH: dict[str, Any] = {"through": True, "from": SO}
THROUGH_ALL: dict[str, Any] = {"through_all": True, "from": SO}
THROUGH_NEXT: dict[str, Any] = {"through_next": True, "from": SO}
#: Fields that choose one of a few words.
_CHOSEN = frozenset({"shape", "along", "ends", "end", "thickness_along", "axis", "portion", "mode", "hand", "tilt_towards"})
#: Fields whose numbers are angles.
_ANGLES = frozenset({"angle", "latitude", "tilt", "turn"})


def value(x: float, unit: str = "mm") -> dict[str, Any]:
    return {"value": x, "unit": unit, "from": SO}


def _place(place: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, x in place.items():
        if name in _ANGLES:
            out[name] = value(x, "deg")
        elif isinstance(x, (int, float)):
            out[name] = {"offset": value(x)}
        elif isinstance(x, tuple):  # (side, distance, to)
            out[name] = {"side": x[0], "distance": value(x[1]), "to": x[2]}
        else:
            out[name] = x
    return out


def outline(*points: tuple[float, ...]) -> dict[str, Any]:
    """A profile: its start, then each point it runs on to, straight, or round an arc's centre (x, y, cx, cy), back to
    its start."""
    rows = [*points[1:], points[0]]
    return {"start": list(points[0]), "from": SO, "segments": [
        {"line_to": list(p)} if len(p) == 2 else {"arc_to": list(p[:2]), "centre": list(p[2:])} for p in rows]}  # fmt: skip


def item(name: str, kind: str, **fields: Any) -> dict[str, Any]:
    """An item: ``on`` as (item, face), ``place`` as {axis: offset or (side, distance, to)} and angles in degrees,
    numbers in millimetres (``count`` and the like as they are)."""
    out: dict[str, Any] = {"id": name, "kind": kind}
    for field, x in fields.items():
        if field == "on":
            out["on"] = {"item": x[0], "face": x[1]}
        elif field == "place":
            out["place"] = _place(x)
        elif field == "at":
            out["at"] = {a: value(c) for a, c in zip("xyz", x, strict=True)}
        elif field == "edges" and isinstance(x, dict):  # by a rule (schema 1.18)
            out["edges"] = x
        elif field == "edges":
            out["edges"] = {"of": x[0], "which": x[1], **({"where_meets": x[2]} if len(x) > 2 else {})}
        elif field == "start":
            out["start"] = {"offset": value(x)}
        elif field == "counterbore":
            out[field] = {"diameter": value(x[0]), "depth": value(x[1])}
        elif field == "countersink":
            out[field] = {"diameter": value(x[0]), "angle": value(x[1], "deg")}
        elif field == "open":
            out["open"] = {"faces": list(x), "from": SO}
        elif field in ("designation", "text"):
            out[field] = {"text": x, "from": SO}
        elif field == "turns":
            out["orientation"] = {"turns": [{"about": {"choose": a, "from": SO}, "angle": value(d, "deg")} for a, d in x]}
        elif field in _CHOSEN and isinstance(x, str):
            out[field] = {"choose": x, "from": SO}
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            out[field] = value(x, "deg" if field in _ANGLES else "mm")
        else:
            out[field] = x
    return out


def report(items: list[dict[str, Any]]) -> Any:
    from forge_spec.checks import check_draft

    return check_draft(*v2_fuzz.draft_of(items), strict=False)


def said(items: list[dict[str, Any]]) -> list[str]:
    """What the spec's checks say of a draft: each problem's kind and message."""
    return [f"{p.kind}: {p.message}" for p in report(items).problems]


def ending(items: list[dict[str, Any]]) -> tuple[str, str]:
    """How a draft ends, checked, built and judged (:func:`v2_fuzz.ends`): its outcome, and why."""
    found = v2_fuzz.ends(items)
    return found["outcome"], " | ".join(found.get("why", []))


def confirmed(items: list[dict[str, Any]]) -> Any:
    from importlib.util import find_spec

    from forge_spec.checks import check_draft
    from forge_spec.lock import lock

    brief, draft = v2_fuzz.draft_of(items)
    if find_spec("OCP") is not None:  # where the compiled library is tested alone there is no kernel, nor a draft with anything to find
        from forge_occ.resolve import resolve_draft  # what the preview finds

        draft = resolve_draft(draft).draft
    return lock(check_draft(brief, draft, strict=False), brief, by="draft", strict=False)


def ways(items: list[dict[str, Any]], key: str) -> dict[str, bool]:
    """Each way of a planned item's that OpenCascade makes, the others as they are, and whether the judge passes it."""
    from forge_checks.judge import Judge
    from forge_checks.view import ViewProxy
    from forge_occ.backend import OccBackend
    from forge_occ.errors import OccError
    from forge_occ.view import BrepView
    from forge_plan import plan
    from forge_plan.errors import PlanError

    spec = confirmed(items)
    made, judge = plan(spec), Judge.of(spec.spec)
    out: dict[str, bool] = {}
    for n, way in enumerate(made.planned(key).constructions):
        try:
            built = OccBackend().build(made.document({key: n}), "part")
        except (OccError, PlanError):  # refused, or not offered here
            continue
        out[way.name] = judge.view(ViewProxy(BrepView(built.shape)), "B-rep", 1).passed
    return out

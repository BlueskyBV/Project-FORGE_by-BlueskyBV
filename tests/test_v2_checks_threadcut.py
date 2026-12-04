"""V2: what is cut into a thread, and what stands in its groove's way (V2-stage4b-0c.md 3.5, revision 28, step 4's
sixty-sixth part; forge_checks.kinds.thread, forge_spec.items.checks.thread._in_its_way).

A fuzz of holes counterbored and countersunk, letters and threads found:

- an M5 rod a hole 0.97 mm across runs through, threaded all along: built,
  and failed by the judge, the hole's wall among the flanks 0.47 mm off the
  thread's profile. What is cut into the threaded stretch is cut into the
  thread too; the judge holds the thread where nothing else is (the points
  on what other items make are left out), and where it starts not on what
  another item cuts away (an M8 rod threaded 8 mm of 20, a hole across it
  short of where the thread starts: a line down the rod entered it again
  past the hole);
- an M20 rod's end bevelled 0.32 mm, then threaded: the bevel lies all
  within the thread's zone, and only on its crests is any of it left; the
  judge looked for its cone and found none. Its surface there is the
  thread's checks' to hold: its own is skipped, said why;
- an M4 peg in a tube's bore, threaded all along: the bore's wall rises
  round its foot, and the groove would cut into it (OpenCascade refused:
  the thread took more than a whole rod's groove). What else is where a
  thread's groove is cut (a boss standing round the side, the wall a peg's
  foot is carried into) is asked about: the thread stopping short of it, or
  the two apart;
- an M4 boss round a rod's side, threaded all along: its groove's end lay on
  the plane touching the rod at the boss's point, along a line on it, and
  OpenCascade's cut left a shell open. Its run-out is the build's
  (thread.md): a hair short of its foot (``forge_plan.threads``);
- a rib 0.43 mm thick on an M16 rod's side, threaded all along: it stood
  between the groove's points, ten degrees apart round the rod, and the
  thread cut into it (OpenCascade refused). What stands near the groove is
  looked for as finely as the box round it needs (its seventy-sixth part).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_ROD = "A block with a threaded rod on it, a hole across the rod or a boss on it."
_SIDE = "A rod with a threaded boss round its side."
_BEVELLED = "A threaded rod, its end bevelled."
_PEG = "A tube with a threaded peg in its bore."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _thread(b: Any, of: str, size: str, length: float | None = None) -> dict[str, Any]:
    found = {"id": "t", "kind": "thread", "words": cite(b, "threaded"), "of": of,
             "designation": {"text": size, "from": {"assumed": size}}, "hand": {"choose": "right", "from": SO}}  # fmt: skip
    if length is not None:
        found["length"] = assumed("long", length)
    return found


def _rod(b: Any, extra: list[dict[str, Any]], size: str = "M8", length: float | None = None) -> list[dict[str, Any]]:
    """An 8 mm rod 20 mm long standing on a block, ``extra`` on it, then its thread."""
    return [
        {"id": "k", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 30.0),
         "width": assumed("wide", 30.0), "height": assumed("high", 10.0)},
        {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", float(size[1:])),
         "length": assumed("long", 20.0), "on": {"item": "k", "face": "+z"}, "place": {"u": MIDDLE, "v": MIDDLE}},
        *extra,
        _thread(b, "r", size, length),
    ]  # fmt: skip


def _across(b: Any, across: float = 2.0) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", across),
            "depth": {"through": True, "from": SO}, "on": {"item": "r", "face": "side"},
            "place": {"angle": assumed("round", 30.0, "deg")}}  # fmt: skip


def _boss(b: Any) -> dict[str, Any]:
    return {"id": "h", "kind": "boss", "words": cite(b, "boss"), "diameter": assumed("across", 3.0),
            "height": assumed("high", 2.0), "on": {"item": "r", "face": "side"},
            "place": {"angle": assumed("round", 30.0, "deg")}}  # fmt: skip


def _peg(b: Any, length: float | None) -> list[dict[str, Any]]:
    """The fuzz's: an M4 peg in a tube's bore, threaded all along (or ``length`` of it)."""
    return [
        {"id": "k", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 43.34),
         "inner_diameter": assumed("bore", 16.64), "length": assumed("long", 51.85)},
        {"id": "r", "kind": "cylinder", "words": cite(b, "peg"), "diameter": assumed("across", 4.0),
         "length": assumed("long", 11.77), "on": {"item": "k", "face": "bore"},
         "place": {"angle": assumed("round", 56.71, "deg")}},
        _thread(b, "r", "M4", length),
    ]  # fmt: skip


def _bevelled(b: Any) -> list[dict[str, Any]]:
    """The fuzz's: an M20 rod's end bevelled 0.32 mm, then threaded all along."""
    return [
        {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 20.0),
         "length": assumed("long", 17.3)},
        {"id": "c", "kind": "chamfer", "words": cite(b, "bevelled"), "size": assumed("bevel", 0.32),
         "edges": {"of": "r", "which": "bottom"}},
        _thread(b, "r", "M20"),
    ]  # fmt: skip


_WAY = "is where t's groove is cut round r copy 1: the thread would cut into it too"

def _side_boss(b: Any) -> list[dict[str, Any]]:
    """The fuzz's: an M4 boss round a rod's side, threaded all along, its foot carried into the side."""
    return [
        {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 25.08),
         "length": assumed("long", 42.6)},
        {"id": "b", "kind": "boss", "words": cite(b, "boss"), "diameter": assumed("across", 4.0),
         "height": assumed("high", 5.14), "on": {"item": "r", "face": "side"},
         "place": {"angle": assumed("round", 152.53, "deg")}},
        _thread(b, "b", "M4"),
    ]  # fmt: skip


_RIB = "A threaded rod with a rib on its side."


def _rib(b: Any, thick: float) -> list[dict[str, Any]]:
    """The fuzz's: an M16 rod 20.87 mm long, threaded all along, a rib ``thick`` standing on its side, between the
    groove's points ten degrees apart (V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-sixth part)."""
    return [
        {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 16.0),
         "length": assumed("long", 20.87)},
        {"id": "i", "kind": "rib", "words": cite(b, "rib"), "length": assumed("long", 5.86),
         "thickness": assumed("thick", thick), "height": assumed("high", 1.82), "on": {"item": "r", "face": "side"},
         "place": {"angle": assumed("round", 346.83, "deg")}, "along": {"choose": "x", "from": SO}},
        _thread(b, "r", "M16"),
    ]  # fmt: skip


#: Each part's brief and items, and what is said of it, or None where it is built and judged.
CASES: dict[str, tuple[str, Any, str | None]] = {
    "an M8 rod a hole runs across, threaded all along": (_ROD, lambda b: _rod(b, [_across(b)]), None),
    "threaded 8 mm of 20, the hole short of where it starts": (_ROD, lambda b: _rod(b, [_across(b)], length=8.0),
                                                               None),
    "an M20 rod's end bevelled 0.32 mm, then threaded (a fuzz's)": (_BEVELLED, _bevelled, None),
    "a boss round the side, threaded all along": (_ROD, lambda b: _rod(b, [_boss(b)]), "h copy 1 " + _WAY),
    "a boss round the side, threaded clear of it": (_ROD, lambda b: _rod(b, [_boss(b)], length=5.0), None),
    "an M4 peg in a bore, threaded all along (a fuzz's)": (_PEG, lambda b: _peg(b, None), "k copy 1 " + _WAY),
    "threaded 8 mm of it, clear of the bore's wall": (_PEG, lambda b: _peg(b, 8.0), None),
    "an M4 boss round a rod's side, threaded all along (a fuzz's)": (_SIDE, _side_boss, None),
    "a rib 0.43 mm thick on an M16 rod's side, threaded all along (a fuzz's)": (_RIB, lambda b: _rib(b, 0.43),
                                                                                "i copy 1 " + _WAY),
}  # fmt: skip


def _report(text: str, make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(text), draft("part", make(number_words(text))), strict=False)


class Said(unittest.TestCase):
    def test_what_is_said(self) -> None:
        for name, (text, make, said) in CASES.items():
            with self.subTest(name):
                found = [p.message for p in _report(text, make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(said in m for m in found), found)


class Compiled(unittest.TestCase):
    def test_the_bevel_in_the_threads_zone_is_the_threads_to_hold(self) -> None:
        from forge_checks.compiler import compile_checks
        from forge_checks.oracle import oracle
        from forge_checks.place import place
        from forge_spec.lock import lock
        from forge_spec.words import number_words

        spec = lock(_report(_BEVELLED, _bevelled), number_words(_BEVELLED), by="draft", strict=False).spec
        placed = place(spec)
        suite = compile_checks(spec, placed, oracle(spec, placed))
        self.assertFalse([c for c in suite.checks if c.id.startswith("c/size")])
        why = [(u.why, u.held_by) for u in suite.unchecked if u.item == "c" and u.field == "size"]
        self.assertTrue(why and "isn't known exactly" in why[0][0] and why[0][1] == "face accounting", why)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name, (text, make, said) in CASES.items():
            if said is not None:
                continue
            with self.subTest(name):
                spec = lock(_report(text, make), number_words(text), by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

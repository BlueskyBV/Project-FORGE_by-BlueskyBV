"""V2: the broad fuzz's own parts (tests/v2_fuzz.py; V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-seventh part).

A seed's draft is the same each time, reads as a draft whatever is drawn, and
its least draft is found by taking away what its fault doesn't need. Two
seeds are run as the run itself runs them, their records summed.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_fuzz
import v2_grid
from v2_occ import needs_occ


class Drawn(unittest.TestCase):
    def test_a_seed_is_one_draft(self) -> None:
        for seed in range(6):
            self.assertEqual(v2_fuzz.draw(seed), v2_fuzz.draw(seed), seed)

    def test_every_draft_reads(self) -> None:
        """What is drawn is a draft, said or not: no field misspelt, none missing."""
        from forge_spec.draft import read_draft

        kinds = set()
        for seed in range(40):
            items = v2_fuzz.draw(seed)
            _, given = v2_fuzz.draft_of(items)
            spec, _ = read_draft(given)
            self.assertIsNotNone(spec, seed)
            kinds |= {item["kind"] for item in items}
        self.assertGreaterEqual(len(kinds), 14, sorted(kinds))

    def test_some_are_kept_as_the_checks_refuse_them(self) -> None:
        """Most drafts are clean, not all: what the checks say of one is run too."""
        clean = [v2_fuzz._clean(v2_fuzz.draw(seed)) for seed in range(40)]
        self.assertGreater(sum(clean), 25)
        self.assertLess(sum(clean), 40)

    def test_ordinary_parts_are_of_round_numbers(self) -> None:
        def sizes(thing: Any) -> list[float]:
            if isinstance(thing, dict):
                return [thing["value"]] if thing.get("unit") == "mm" else [x for v in thing.values() for x in sizes(v)]
            return [x for v in thing for x in sizes(v)] if isinstance(thing, list) else []

        def whole(first: int) -> float:
            every = [x for seed in range(first, first + 30) for x in sizes(v2_fuzz.draw(seed))]
            return sum(abs(2 * x - round(2 * x)) < 1e-9 for x in every) / len(every)

        self.assertGreater(whole(400_000), 0.6)
        self.assertLess(whole(0), 0.5)

    def test_every_plain_combination_reads_and_most_are_clean(self) -> None:
        """Those the checks have something to say of are few, and of what doesn't fit or isn't made yet: no field misspelt."""
        from forge_spec.checks import check_draft

        every = v2_grid.grid()
        self.assertEqual(len({name for name, _ in every}), len(every))
        self.assertEqual(v2_fuzz.draw(v2_grid.FIRST + 7), list(every[7][1]))
        said = 0
        for name, items in every[::23]:
            with self.subTest(name):
                problems = check_draft(*v2_fuzz.draft_of(items), strict=False).problems
                self.assertTrue(all("fit" in p.message or "yet" in p.message or p.kind == "unable" for p in problems), problems)
                said += bool(problems)
        self.assertLess(said, len(every) / 23 / 8)


class Shrunk(unittest.TestCase):
    def test_what_a_fault_does_not_need_is_taken_away(self) -> None:
        """A fault of a hole deeper than 3 mm in a block, among other things: the block and the hole are left."""
        size = v2_fuzz._mm
        items: list[dict[str, Any]] = [
            {"id": "blo1", "kind": "block", "length": size(20.37), "width": size(20.0), "height": size(10.0)},
            {"id": "bos2", "kind": "boss", "on": {"item": "blo1", "face": "+z"}, "diameter": size(5.0), "height": size(3.0)},
            {"id": "hol3", "kind": "hole", "on": {"item": "blo1", "face": "+z"}, "diameter": size(2.0), "depth": size(4.53),
             "place": {"u": {"offset": size(3.21)}}, "start": {"offset": size(1.0)}},
            {"id": "fil4", "kind": "fillet", "edges": {"of": "bos2", "which": "top"}, "radius": size(0.5)},
        ]  # fmt: skip

        def ends(given: list[dict[str, Any]], *, files: bool = False, judged: bool = True) -> dict[str, Any]:
            deep = any(i["kind"] == "hole" and i["depth"]["value"] > 3 for i in given)
            return {"outcome": "held", "why": ["a hole 4 mm deep"]} if deep else {"outcome": "passed"}

        with mock.patch.object(v2_fuzz, "ends", ends):
            left = v2_fuzz.shrink(items, say=lambda _: None)
        self.assertEqual([i["id"] for i in left], ["blo1", "hol3"])
        self.assertEqual(left[1]["depth"]["value"], 5.0)
        self.assertNotIn("start", left[1])
        self.assertEqual(left[1]["place"], {})

    def test_a_fault_is_named_without_its_numbers(self) -> None:
        one = {"outcome": "held", "why": ["B-rep: checks: hol3.width: fail: 1.234 mm off"]}
        other = {"outcome": "held", "why": ["B-rep: checks: hol12.width: fail: 0.5 mm off"]}
        self.assertEqual(v2_fuzz.fault_of(one), v2_fuzz.fault_of(other))
        self.assertIsNone(v2_fuzz.fault_of({"outcome": "said", "why": ["fault: no"]}))


@needs_occ
class Run(unittest.TestCase):
    def test_two_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(v2_fuzz.main(["--from", "1", "--to", "3", "--workers", "2", "--out", folder]), 0)
            records = [json.loads(x) for x in Path(folder, "records.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(sorted(r["seed"] for r in records), [1, 2])
            self.assertEqual({r["outcome"] for r in records}, {"passed"})
            self.assertIn("2 drafts", Path(folder, "report.md").read_text(encoding="utf-8"))
            self.assertEqual(v2_fuzz.main(["--sum", folder]), 0)


if __name__ == "__main__":
    unittest.main()

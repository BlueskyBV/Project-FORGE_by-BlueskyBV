"""The tests mode's split of the test files over its runners (.github/test_shard.py, forge-runs.yml).

- **Each once:** the shards together are the test files, each in one
  shard, for any number of runners, the files named twice or in any order.
- **Even:** longest first, each to the runner with the least so far: no
  runner's share is more than the longest file over a runner's mean; a
  file longer than the mean is a runner of its own; a new file counts as a
  minute.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / ".github" / "test_shard.py"


def _module() -> object:
    spec = importlib.util.spec_from_file_location("test_shard", SCRIPT)
    assert spec is not None and spec.loader is not None
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


class EachOnce(unittest.TestCase):
    def test_the_shards_are_the_files(self) -> None:
        shard = _module()
        files = sorted(str(p.relative_to(ROOT).as_posix()) for p in (ROOT / "tests").glob("test_*.py"))
        took = shard.seconds()  # type: ignore[attr-defined]
        for n in (1, 3, 8, 20):
            with self.subTest(shards=n):
                split = shard.shares([*reversed(files), files[0]], n, took)  # type: ignore[attr-defined]
                self.assertEqual(len(split), n)
                self.assertEqual(sorted(f for share in split for f in share), files)

    def test_the_script_prints_a_share(self) -> None:
        shard = _module()
        files = ["tests/a.py", "tests/b.py", "tests/c.py"]
        printed = [subprocess.run([sys.executable, str(SCRIPT), "2", str(k), *files], capture_output=True, text=True,
                                  check=True).stdout.split() for k in (0, 1)]  # fmt: skip
        self.assertEqual(printed, shard.shares(files, 2, shard.seconds()))  # type: ignore[attr-defined]


class Even(unittest.TestCase):
    def test_longest_first_to_the_least(self) -> None:
        shard = _module()
        took = {"a": 100.0, "b": 40.0, "c": 30.0, "d": 20.0, "e": 10.0}
        self.assertEqual(shard.shares(list(took), 2, took), [["a"], ["b", "c", "d", "e"]])  # type: ignore[attr-defined]
        self.assertEqual(shard.shares(["x", "y"], 2, {}), [["x"], ["y"]])  # type: ignore[attr-defined]
        self.assertEqual(shard.UNKNOWN, 60.0)  # type: ignore[attr-defined]

    def test_no_share_more_than_the_longest_over_the_mean(self) -> None:
        shard = _module()
        took = shard.seconds()  # type: ignore[attr-defined]
        self.assertGreater(len(took), 100)
        files = list(took)
        for n in (4, 8, 12):
            with self.subTest(shards=n):
                split = shard.shares(files, n, took)  # type: ignore[attr-defined]
                mean, longest = sum(took.values()) / n, max(took.values())
                for share in split:
                    load = sum(took[f] for f in share)
                    self.assertLessEqual(load, mean + longest)
                    if any(took[f] > mean for f in share):
                        self.assertEqual(len(share), 1, share)


if __name__ == "__main__":
    unittest.main()

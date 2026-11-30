"""One runner's share of the test files: python .github/test_shard.py SHARDS INDEX FILE... prints its files.

The files go longest first, each to the runner with the least so far (the first of those), by the seconds a
runner last took over each (.github/test_seconds.txt, a "seconds path" a line; a file it doesn't hold, a new
one, counts as a minute). The shards together are the files, each once, and each runner's share takes about
as long as another's but for a file longer than a share, which is about a runner of its own. Dealt round
in turn instead, the two longest shared runners: 80 minutes against 20 (30 Nov 2026).
"""

from __future__ import annotations

import sys
from pathlib import Path

#: Seconds for a file .github/test_seconds.txt doesn't hold.
UNKNOWN = 60.0
#: Each file's seconds, as a runner last took them.
SECONDS = Path(__file__).resolve().parent / "test_seconds.txt"


def seconds(path: Path = SECONDS) -> dict[str, float]:
    """Each file's seconds, as a runner last took them."""
    found: dict[str, float] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                took, name = line.split()
                found[name] = float(took)
    return found


def shares(files: list[str], shards: int, took: dict[str, float]) -> list[list[str]]:
    """The files split over the shards, longest first, each to the runner with the least so far."""
    loads = [0.0] * shards
    out: list[list[str]] = [[] for _ in range(shards)]
    for name in sorted(dict.fromkeys(files), key=lambda f: (-took.get(f, UNKNOWN), f)):
        k = min(range(shards), key=lambda i: (loads[i], i))
        out[k].append(name)
        loads[k] += took.get(name, UNKNOWN)
    return out


if __name__ == "__main__":
    n, index = int(sys.argv[1]), int(sys.argv[2])
    print(" ".join(shares(sys.argv[3:], n, seconds())[index]))

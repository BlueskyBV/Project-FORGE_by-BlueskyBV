"""V2: a joint rounded or bevelled twice said (V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-ninth part;
forge_spec.items.checks._common.earlier_joint).

The fuzz of holes, letters and threads found a post's joint with the block
it stands on bevelled 0.21 mm, then 0.94 mm: the second found no edge, and
the part was built with the first alone, which the judge failed. An edge is
rounded or bevelled once (edges.md): a joint another rounding has already,
named from either side, is the writer's to fix, as a body's own edges are.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft

_TEXT = "A block with a post on it, the joint bevelled."
MIDDLE = {"centred": {"assumed": "middle"}}


def _part(b: Any, *joints: tuple[str, str, float]) -> list[dict[str, Any]]:
    """A block, a post on its -z face, and a bevel of their joint for each (of, where it meets, size)."""
    return [
        {"id": "k", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 38.44),
         "width": assumed("wide", 35.04), "height": assumed("high", 27.09)},
        {"id": "p", "kind": "post", "words": cite(b, "post"), "length": assumed("long", 4.88),
         "width": assumed("wide", 5.38), "height": assumed("high", 4.3), "on": {"item": "k", "face": "-z"},
         "place": {"u": MIDDLE, "v": MIDDLE}},
        *({"id": f"c{n}", "kind": "chamfer", "words": cite(b, "bevelled"), "size": assumed("bevel", size),
           "edges": {"of": of, "which": "joint", "where_meets": meets}} for n, (of, meets, size) in enumerate(joints)),
    ]  # fmt: skip


_TWICE = "c1 bevels the joint where {} meets {}, which c0 has already: an edge is rounded or bevelled once"

#: Each part, and what is said of it, or None where nothing is.
CASES: dict[str, tuple[Any, str | None]] = {
    "bevelled 0.21 mm, then 0.94 mm (a fuzz's)": (lambda b: _part(b, ("p", "k", 0.21), ("p", "k", 0.94)),
                                                  _TWICE.format("p", "k")),
    "named from the other side the second time": (lambda b: _part(b, ("p", "k", 0.21), ("k", "p", 0.94)),
                                                  _TWICE.format("k", "p")),
    "once": (lambda b: _part(b, ("p", "k", 0.94)), None),
}


class Said(unittest.TestCase):
    def test_what_is_said(self) -> None:
        from forge_spec.checks import check_draft
        from forge_spec.words import number_words

        for name, (make, said) in CASES.items():
            with self.subTest(name):
                b = number_words(_TEXT)
                found = [p.message for p in check_draft(b, draft("part", make(b)), strict=False).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(said in m for m in found), found)


if __name__ == "__main__":
    unittest.main()

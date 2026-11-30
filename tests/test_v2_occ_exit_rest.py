"""V2 stage 3's exit test, its second half of every other recorded document (tests/test_v2_occ_exit.py, item 1).

Every recorded document but the golden clevis and the zoo's, every second
one by name from the second: converted to v2, built exactly by OpenCascade,
built again by V1's implicit kernel and held to it, exported, re-opened by
OpenCascade and by FreeCAD where it can be run, as tests/test_v2_occ_exit.py
does with the first half. Run apart, as a file of its own, so that the two
halves share the time over two runners; each writes its parts to the one
report, ``runs/stage3_step/report.json``, keeping what the other wrote.
"""

from __future__ import annotations

import unittest

from test_v2_occ_exit import _write_report, check, others
from v2_occ import needs_occ


@needs_occ
class TheOtherHalfAgreesAndReopens(unittest.TestCase):
    """Item 1 and 2's second half: built both ways, agreeing, exported and re-opened."""

    @classmethod
    def tearDownClass(cls) -> None:
        _write_report()

    def test_every_other_recorded_document_the_second_half(self) -> None:
        found = others()[1::2]
        self.assertGreaterEqual(len(found), 50)
        for name, text in found:
            with self.subTest(name):
                check(self, name, text)


if __name__ == "__main__":
    unittest.main()

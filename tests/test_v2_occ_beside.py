"""V2: the second kernel asked in a process of its own, beside the rest of a build (forge_occ.beside; V2-stage4b-0d1.md,
5): the same answer as in the build's, of the same part or none."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import THROUGH, confirmed, item

PLATE = [item("p", "block", length=30, width=20, height=6), item("h", "hole", on=("p", "+z"), diameter=8, depth=THROUGH),
         item("f", "fillet", radius=1.5, edges=("p", "vertical"))]  # fmt: skip


def _made(items: list[dict[str, Any]]) -> tuple[Any, Any]:
    from forge_occ.planned import build_plan
    from forge_plan import plan

    planned = plan(confirmed(items))
    built = build_plan(planned)
    assert built.result is not None
    return planned.document(built.choice), built.result


@needs_occ
class BesideTests(unittest.TestCase):
    def test_its_answer_is_the_one_given_here(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.beside import SecondKernel
        from forge_occ.export import StepPart, write_step

        document, result = _made(PLATE)
        other = SecondKernel()
        other.ask(document, "part", result.shape)
        write_step([StepPart("p", result.shape)])  # which clears the marks OpenCascade's checker left on the part
        found = other.answer()
        self.assertIsNotNone(found)
        self.assertEqual(found.as_dict(), agree(document, "part", exact=result).as_dict())
        self.assertIsNone(other.answer())  # asked once

    def test_another_part_s_is_none(self) -> None:
        from forge_occ.beside import SecondKernel

        document, _ = _made(PLATE)
        _, another = _made(PLATE[:2])
        other = SecondKernel()
        other.ask(document, "part", another.shape)
        self.assertIsNone(other.answer())

    def test_one_gone_gives_none(self) -> None:
        from forge_occ.beside import SecondKernel

        document, result = _made(PLATE)
        other = SecondKernel()
        assert other._process is not None
        other._process.kill()
        other._process.wait()
        other.ask(document, "part", result.shape)
        self.assertIsNone(other.answer())

    def test_a_build_ends_the_same(self) -> None:
        from forge_cli.build import run_build
        from forge_cli.spec import _write_confirmed

        turned = [{**PLATE[0], "orientation": {"turns": [{"about": {"choose": "z", "from": {"assumed": "so"}},
                                                          "angle": {"value": 30, "unit": "deg", "from": {"assumed": "so"}}}]}},
                  *PLATE[1:]]  # fmt: skip
        for name, items in (("as drafted", PLATE), ("turned whole", turned)):
            verdicts = []
            for beside in (False, True):
                with tempfile.TemporaryDirectory() as folder:
                    run, out = Path(folder) / "run", Path(folder) / "build"
                    _write_confirmed(run, confirmed(items), None)
                    said: list[str] = []
                    run_build(run, out=out, sealer=None, say=said.append, seed=1, formats=("stl",), beside=beside)
                    verdict = json.loads((out / "verdict.json").read_text(encoding="utf-8"))
                    judged = json.loads((out / "record" / "judge.json").read_text(encoding="utf-8"))
                self.assertTrue(any(line.startswith("Second kernel") and "agrees" in line for line in said), said)
                del verdict["seconds"], verdict["spec"]["from"]
                verdicts.append((verdict, judged["agreement"], judged["files"]))
            with self.subTest(name):
                self.assertEqual(*verdicts)


if __name__ == "__main__":
    unittest.main()

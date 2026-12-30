"""V2: a part's STEP file judged as Forge's own reader reads it (forge_cli.steps; docs/V2-stage4b-0d1.md, 10): passed,
its topology not asked; one that writes what the reader doesn't read judged as OpenCascade reads it, and said so; one
it finds wrong refused; and OpenCascade's reading held to Forge's.
"""

from __future__ import annotations

import contextlib
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_exit4
from forge_checks import stepview
from forge_checks.capabilities import QUESTIONS, SOURCES, applicable
from forge_checks.judge import Judge
from forge_checks.part21 import StepTextError, StepUnreadError
from forge_checks.view import Capability, ViewProxy
from forge_eval.generator import generate
from v2_occ import needs_occ

with contextlib.suppress(ImportError):  # no OpenCascade here: every class below is skipped
    from forge_cli import steps
    from forge_occ.errors import OperationError
    from forge_occ.export import StepPart, write_step

#: A generated part turned as a whole, with holes, a pocket and a rounding: one its file's faces are cut in two for.
SEED = 1022


@needs_occ
class TheFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = v2_exit4._spec(generate(SEED).items)
        _, built = v2_exit4._built(spec)
        cls.shape, cls.judge = built.result.shape, Judge.of(spec)

    def judged(self) -> Any:
        return steps.judged_step(self.shape, "part", self.judge, 7, "part.step")

    def test_as_forge_s_own_reader_reads_it(self) -> None:
        made = self.judged()
        self.assertEqual(made.read_back["read_by"], "Forge's own reader")
        self.assertEqual((made.found.name, made.found.source), ("part.step", "step-text"))
        self.assertEqual(v2_exit4._held(made.found), [])
        self.assertTrue(made.found.passed)
        self.assertIsNone(made.found.topology)
        self.assertIsNone(made.found.as_dict()["topology"])
        self.assertGreater(made.found.accounting.built.points, 10_000)
        self.assertEqual(made.found.accounting.spec.missed, 0)
        self.assertTrue(made.found.probes)
        # What needs lines cast through it, or a face's own facts, isn't asked of it.
        needs = {c.id: c.needs for c in self.judge.suite.checks}
        self.assertTrue(all(not needs[c] <= QUESTIONS["step-text"] for c in made.found.not_applicable))
        self.assertIsNone(self.judge.first_failure(ViewProxy(stepview.open_step(made.data)), 7))

    def test_what_it_doesn_t_read_is_judged_as_open_cascade_does(self) -> None:
        with mock.patch.object(stepview, "open_step", side_effect=StepUnreadError("#7: a HELIX isn't a curve read here")):
            made = self.judged()
        self.assertIn("a HELIX isn't a curve read here", made.read_back["read_by"])
        self.assertEqual(made.found.source, "step-file")
        self.assertTrue(made.found.passed)

    def test_what_it_finds_wrong_is_refused(self) -> None:
        with (mock.patch.object(stepview, "open_step", side_effect=StepTextError("#7: its loops run round it the wrong way")),
              self.assertRaises(OperationError) as raised):  # fmt: skip
            self.judged()
        self.assertIn("the wrong way", str(raised.exception))

    def test_two_readings_apart_are_refused(self) -> None:
        def moved(shape: Any) -> Any:
            points, off = edges(shape)
            return points + np.array([0.0, 0.0, 1e-3]), off

        edges = steps._edges_of
        with mock.patch.object(steps, "_edges_of", moved), self.assertRaises(OperationError) as raised:
            self.judged()
        self.assertIn("otherwise than Forge's own reader", str(raised.exception))

    def test_another_part_s_file_is_held(self) -> None:
        """The judge holds a file of a part a hair different: the same spec's, one of its sizes other by 0.05 mm."""
        case = generate(SEED)
        items = [dict(i) for i in case.items]
        body = next(i for i in items if i["id"] == "body")
        size = next(k for k in ("height", "length", "width", "diameter") if k in body)
        body[size] = {**body[size], "value": body[size]["value"] + 0.05}
        _, built = v2_exit4._built(v2_exit4._spec(items))
        view = stepview.open_step(write_step([StepPart("part", built.result.shape)]))
        self.assertFalse(self.judge.view(ViewProxy(view), "STEP", 7).passed)
        self.assertIsNotNone(self.judge.first_failure(ViewProxy(view), 7))


class TheTable(unittest.TestCase):
    def test_what_its_own_reading_is_asked(self) -> None:
        self.assertIn("step-text", SOURCES)
        self.assertEqual(applicable("step-text", frozenset({Capability.CLASSIFY, Capability.COVERAGE}), ("hole",)).value, "exact")
        for question in (Capability.CROSSINGS, Capability.TOPOLOGY, Capability.FACES, Capability.EDGES):
            self.assertEqual(applicable("step-text", frozenset({question}), ("hole",)).value, "not applicable")


if __name__ == "__main__":
    unittest.main()

"""V2: a round-ended tab's rim rounded and bevelled (tab.md, "Edges"; edges.md): its vertical edges run on smoothly into
the half-circles round its top, so either name takes all of it, round each broad face from its foot, round its end, and
down to its foot.

- The judge's shape of it, by either name the same, held to a ball rolled round the rim.
- What the solver says: too big, as big as fits, named twice, something within it on a broad face.
- Built and judged: on a flat face, turned in it, round a side, on a ball, on a cone; all half-disc; with its files.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_fuzz
from forge_checks.oracle import oracle
from forge_checks.place import place
from forge_checks.view import Side
from v2_occ import needs_occ
from v2_short import confirmed, item

PLATE = item("p", "block", length=60, width=50, height=16)
HOSTS: dict[str, tuple[dict[str, Any], tuple[str, str], dict[str, float], str]] = {
    "a plate": (PLATE, ("p", "+z"), {}, "v"),
    "turned on a plate": (PLATE, ("p", "+z"), {"turn": 25.0}, "v"),
    "round a rod's side": (item("p", "cylinder", diameter=36, length=50), ("p", "side"), {"angle": 40.0}, "z"),
    "on a ball": (item("p", "sphere", diameter=50, portion="whole"), ("p", "surface"),
                  {"latitude": 30.0, "angle": 50.0}, "z"),
    "on a cone": (item("p", "cone", base_diameter=50, top_diameter=30, length=45), ("p", "side"), {"angle": 70.0}, "z"),
}  # fmt: skip


def tab(host: str, long: float = 16.0, wide: float = 12.0, thick: float = 5.0) -> list[dict[str, Any]]:
    body, on, where, thin = HOSTS[host]
    return [body, item("t", "tab", on=on, length=long, width=wide, thickness=thick, thickness_along=thin, end="round",
                       place=dict(where))]  # fmt: skip


def rounded(size: float, which: str) -> dict[str, Any]:
    return item("r", "fillet", radius=size, edges=("t", which))


def bevelled(size: float, which: str) -> dict[str, Any]:
    return item("r", "chamfer", size=size, edges=("t", which))


class ItsShape(unittest.TestCase):
    def test_either_name_is_all_of_its_rim(self) -> None:
        size, w, t, long = 1.5, 6.0, 2.5, 16.0
        points = np.random.default_rng(1).uniform((-6.2, -2.7, 16.0), (6.2, 2.7, 32.3), (40000, 3))
        # In its broad face, how far inside its outline: its two sides, and its half-circle about (0, long - w).
        across, up = np.abs(points[:, 0]), points[:, 2] - 16.0
        inside = np.where(up <= long - w, w - across, w - np.hypot(across, up - (long - w)))
        under = t - np.abs(points[:, 1])
        within = np.minimum(inside, under) >= 0
        corner = (inside < size) & (under < size)
        cut = {"fillet": np.hypot(size - inside, size - under) > size, "chamfer": inside + under < size}
        for made in (rounded, bevelled):
            for which in ("vertical", "top"):
                asked = made(size, which)
                with self.subTest(asked["kind"], which=which):
                    spec = confirmed([*tab("a plate"), asked]).spec
                    side = oracle(spec, place(spec)).classify(points)
                    held = within & ~(corner & cut[asked["kind"]])
                    self.assertFalse(bool((side == Side.UNKNOWN).any()))
                    self.assertFalse(bool((held & (side == Side.OUT)).any()))
                    self.assertFalse(bool((~held & (side == Side.IN)).any()))


class Said(unittest.TestCase):
    def said(self, *items: dict[str, Any]) -> str:
        found = v2_fuzz.ends(list(items), judged=False)
        return " ".join(found["why"]) if found.get("outcome") == "said" else ""

    def test_what_is_said(self) -> None:
        for which in ("vertical", "top"):
            self.assertIn("doesn't fit on t's", self.said(*tab("a plate"), rounded(2.6, which)))
            self.assertIn("is as big as fits there", self.said(*tab("a plate"), rounded(2.5, which)))
        both = [*tab("a plate"), rounded(1.0, "vertical"), {**bevelled(1.0, "top"), "id": "s"}]
        self.assertIn("an edge is rounded or bevelled once", self.said(*both))
        # A hole in a broad face, 1 mm inside the round end's edge all round there.
        hole = item("h", "hole", on=("t", "+y"), diameter=6, depth=2, place={"v": 4.0})
        self.assertIn("h copy 1 on t's +y face is within", self.said(*tab("a plate"), hole, rounded(2.0, "vertical")))
        self.assertEqual(self.said(*tab("a plate"), hole, rounded(0.9, "vertical")), "")


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_wherever_it_stands(self) -> None:
        for name in HOSTS:
            for asked in (rounded(1.0, "vertical"), bevelled(0.8, "top")):
                with self.subTest(name, asked=asked["kind"]):
                    found = v2_fuzz.ends([*tab(name), asked])
                    self.assertEqual((found["outcome"], found.get("why", [])), ("passed", []))

    def test_all_half_disc_and_files(self) -> None:
        self.assertEqual(v2_fuzz.ends([*tab("a plate", long=6.0), rounded(1.0, "vertical")])["outcome"], "passed")
        self.assertEqual(v2_fuzz.ends([*tab("a plate"), rounded(2.3, "top")], files=True)["outcome"], "passed")

    def test_round_both_faces_the_volume(self) -> None:
        # What a quarter round takes along the rim: its section by the way its middle goes, twice.
        from forge_occ.planned import build_plan
        from forge_plan import plan
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps

        def volume(items: list[dict[str, Any]]) -> float:
            built = build_plan(plan(confirmed(items))).result
            assert built is not None
            props = GProp_GProps()
            BRepGProp.VolumeProperties_s(built.shape, props, 1e-9)
            return float(props.Mass())

        s = 1.5
        section = s * s * (1 - math.pi / 4)
        middle = s * (10 - 3 * math.pi) / (12 - 3 * math.pi)  # how far in from the edge the section's middle is
        along = 2 * 10.0 + math.pi * (6.0 - middle)
        taken = volume(tab("a plate")) - volume([*tab("a plate"), rounded(s, "vertical")])
        self.assertAlmostEqual(taken, 2 * section * along, places=5)


if __name__ == "__main__":
    unittest.main()

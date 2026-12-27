"""The H + CH4 comparison without i-PI and spectral-instanton.

The tables come from stored rows. A small program takes the place of i-PI where
its output files matter.
"""

import contextlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import hch4_ipi as harness

EXACT = 11.45


def _ring(half_beads, ln_kappa, gradients=100, tolerance=(1e-7, 1e-7, 1e-4)):
    return {
        "level": "ring",
        "temperature_K": 150.0,
        "half_beads": half_beads,
        "tolerance": tolerance,
        "gradients": gradients,
        "wall_s": 0.5,
        "ln_kappa": ln_kappa,
    }


def _error(beads, second, fourth=0.0):
    return EXACT + second / beads**2 + fourth / beads**4


class Extrapolation(unittest.TestCase):
    def test_two_levels_remove_the_leading_term(self):
        two, three = harness.extrapolated((20, 40), [_error(p, 7.0) for p in (20, 40)])
        self.assertAlmostEqual(two, EXACT, delta=1e-13)
        self.assertIsNone(three)

    def test_three_levels_remove_the_next_term(self):
        beads = (20, 40, 80)
        two, three = harness.extrapolated(
            beads, [_error(p, 7.0, -900.0) for p in beads]
        )
        self.assertGreater(abs(two - EXACT), 1e-6)
        self.assertAlmostEqual(three, EXACT, delta=1e-13)

    def test_the_levels_need_not_double(self):
        # The second ladder lacks a level that did not converge.
        for beads in ((40, 60, 80), (20, 80, 160)):
            _, three = harness.extrapolated(
                beads, [_error(p, 7.0, -900.0) for p in beads]
            )
            self.assertAlmostEqual(three, EXACT, delta=1e-13)

    def test_one_level_has_nothing_to_extrapolate(self):
        self.assertEqual(harness.extrapolated((20,), [EXACT]), (None, None))


class Run(unittest.TestCase):
    """`Driver.run` with a program that opens the socket and says what i-PI says."""

    SERVER = """
import re
import time
from pathlib import Path

settings = Path("input.xml").read_text()
socket = Path("/tmp/ipi_" + re.search("<address>(.*)</address>", settings)[1])
socket.touch()
while not Path("log.driver").read_text():
    time.sleep(0.005)
print("Instanton optimization STEP 0")
if "<energy> 1.0 </energy>" in settings:
    Path("inst.instanton_FINAL_7.xyz").touch()
print("@Exit step: Energy difference: 0.1")
socket.unlink()
"""

    def test_an_old_result_does_not_pass_for_convergence(self):
        fields = {"beads": 4, "ensemble": "", "force": 1.0, "position": 1.0}
        fields |= {"start": "", "hessian": ""}
        with tempfile.TemporaryDirectory() as folder:
            root, work = Path(folder, "i-pi"), Path(folder, "work")
            for place in (root / "bin", root / "drivers/f90", work):
                place.mkdir(parents=True)
            (root / "bin/i-pi").write_text(self.SERVER)
            client = root / "drivers/f90/driver.x"
            client.write_text("#!/bin/sh\necho GETFORCE\n")
            client.chmod(0o755)
            driver = harness.Driver(root)
            cost = driver.run(work, True, energy=1.0, **fields)
            self.assertEqual((cost["steps"], cost["gradients"]), (1, 1))
            with self.assertRaises(harness.NotConverged) as stop:
                driver.run(work, True, energy=0.0, **fields)
            self.assertEqual(stop.exception.cost["gradients"], 1)


class Table(unittest.TestCase):
    def test_a_level_costs_the_levels_below_it(self):
        # In any order of the file.
        levels = [_ring(p, _error(2 * p, 7.0), 10 * p) for p in (40, 10, 20)]
        rows = list(harness.ipi_rows(levels, EXACT))
        self.assertEqual([row[:2] for row in rows], [(20, 100), (40, 300), (80, 700)])
        self.assertAlmostEqual(rows[-1][2], 1.5)
        self.assertAlmostEqual(rows[0][3][0], 7.0 / 20**2)
        self.assertIsNone(rows[0][3][1])

    def test_the_cheapest_row_is_inside_the_limit(self):
        rows = [(100, 2e-2, "coarse"), (700, 1e-5, "fine"), (300, 1e-4, "middle")]
        self.assertEqual(harness.cheapest(rows, 1e-4), (300, 1e-4, "middle"))
        self.assertEqual(harness.cheapest(rows, 9e-5), (700, 1e-5, "fine"))
        self.assertIsNone(harness.cheapest(rows, 1e-6))

    def test_both_programs_are_compared_with_the_certified_run(self):
        spectral = [
            {
                "temperature_K": 150.0,
                "setting": setting,
                "ln_kappa": EXACT + error,
                "bar": bar,
                "gradients": gradients,
                "wall_s": 0.25,
            }
            for setting, error, bar, gradients in (
                (harness.CERTIFIED, 0.0, 6.4e-8, 40000),
                ("interpolated, target 1e-4", -2e-5, 6e-5, 5380),
            )
        ]
        failed = {
            "level": "failed",
            "temperature_K": 150.0,
            "half_beads": 5,
            "steps": 200,
            "gradients": 1000,
        }
        looser = [
            _ring(p, _error(2 * p, 7.0) + 3e-5, 30 * p, (5e-6, 5e-6, 1e-3))
            for p in (10, 20)
        ]
        with tempfile.TemporaryDirectory() as folder:
            files = {
                "tight": [{"level": "saddle"}, failed, _ring(10, _error(20, 7.0), 960)],
                "loose": [{"level": "saddle"}, *looser],
                "spectral": spectral,
            }
            for name, rows in files.items():
                text = "".join(json.dumps(row) + "\n" for row in rows)
                Path(folder, name).write_text(text)
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                harness.print_table(
                    Namespace(
                        ipi=[Path(folder, "tight"), Path(folder, "loose")],
                        spectral=Path(folder, "spectral"),
                    )
                )
        lines = printed.getvalue().splitlines()
        # This program is judged by the bar that it states and by its error.
        ours = "| 5380 | interpolated, target 1e-4 "
        self.assertIn(
            f"| 150 | 1e-04 | 900 | 40 beads, two levels, loose {ours}{ours}|",
            lines,
        )
        self.assertIn(
            "| 150 | 1e-05 |  |  | 40000 | certified | 40000 | certified |", lines
        )
        # The first level counts also when it did not converge.
        self.assertIn(
            "i-PI, tight: 10 beads in the first level, tolerances 1e-07, 1e-07, 0.0001",
            lines,
        )
        self.assertIn(
            "i-PI, loose: 20 beads in the first level, tolerances 5e-06, 5e-06, 0.001",
            lines,
        )
        self.assertIn("| 150 | 20 | 960 | 0.5 | +1.8e-02 |  |  |", lines)
        self.assertIn(
            "i-PI did not converge at 150 K with 10 beads in 200 steps and "
            "1000 gradients, which are not added.",
            lines,
        )
        self.assertIn(
            "| 150 | interpolated, target 1e-4 | 5380 | 0.25 | -2.0e-05 | 6.0e-05 |",
            lines,
        )


if __name__ == "__main__":
    unittest.main()

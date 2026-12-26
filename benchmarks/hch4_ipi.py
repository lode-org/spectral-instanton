#!/usr/bin/env python3
"""H + CH4 instanton rates on the CBE surface: gradients and time against i-PI.

    hch4_ipi.py ipi I_PI_ROOT WORK ipi.jsonl
    hch4_ipi.py spectral PROGRAM LIBCBE WORK spectral.jsonl
    hch4_ipi.py table spectral.jsonl ipi.jsonl [ipi.jsonl ...]

Both programs take the surface from one Fortran source, the same masses and the
Boltzmann constant of i-PI. The value is ln kappa, the instanton rate over the
rate of harmonic transition-state theory with quantum vibrations. A certified
run of spectral-instanton is the reference of both. The driver of i-PI takes its
forces as differences of the energy, and spectral-instanton takes the gradient
of the source, whose rounded unit constant makes it smaller by a factor of
1 - 2.1e-6. So the reference is good to about 4e-6 for i-PI at 150 K, and to
less than 2e-6 from 200 K on.

`ipi` starts from the example that i-PI ships for this reaction. Every level
doubles the beads and starts from the path and the Hessian of the level below,
interpolated with i-PI's own normal-mode scaling. A level is one ordinary run
with the Fortran driver on a unix socket. Its gradients are the requests that
the driver answered. `table` adds the levels with fewer beads to the cost of a
level. The first level of a temperature starts from the last level of the
temperature before, and that is not added. A level that reaches the step limit
of its input is recorded as failed, and the next one starts from the same path.
`table` names it and does not add its gradients. The saddle and its Hessian have
a row of their own and are not added either.

i-PI's `instanton_postproc.py` prints three decimals, so ln kappa comes from
the RESTART file with the expressions of that script. The full ring is split
into the vectors that are even and odd under the reflection of the path. That
halves the matrices and changes no eigenvalue. The vibrations of the saddle are
those of a ring with as many beads as the instanton, which converges faster
than the vibrations of a continuous path.

The error of a ring of P beads falls as P^-2. `table` also removes the leading
term with two levels, and the P^-4 term with three. A small part of the error
stays with any number of beads, because i-PI takes its final Hessians as
differences of gradients over a step of 0.001 bohr. The value from 80, 160 and
320 beads is off by 5.0e-6, 1.8e-5, 4.0e-5 and 9.9e-5 at 300, 250, 200 and
150 K. With half the step (`d` in `ipi/utils/hesstools.py`) it is off by
1.3e-6, 6.0e-6, 1.2e-5 and 3.1e-5.

`table` first prints the fewest gradients for a given error. For i-PI that is
the cheapest level of all ladders whose error against the reference is small
enough, extrapolated or not. A ladder has the name of its file. For
spectral-instanton it is the cheapest setting whose own stated bar is small
enough, and beside it the cheapest one by its error against the reference, the
rule for i-PI. A user of either program does not know that error.

spectral-instanton solves every temperature on its own. A product of the Hessian
with a direction counts as two gradients there, the price of a central difference.
"""

import argparse
import json
import math
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GEOMETRY = ROOT / "crates/spectral-instanton/examples/geometries/h-ch4-cbe.xyz"
TEMPERATURES = (300.0, 250.0, 200.0, 150.0)

# i-PI

EXAMPLE = "examples/features/ring_polymer_instanton/rates_multiD_CH4_H"
CELL = 200.0
INPUT = """<simulation mode='static' verbosity='medium'>
  <output prefix='inst'>
    <properties stride='1' filename='out'> [ step, potential{{electronvolt}} ] </properties>
  </output>
  <total_steps>200</total_steps>
  <ffsocket name='ch4hcbe' mode='unix'>
    <address>{address}</address>
    <latency>1e-4</latency>
  </ffsocket>
  <system>
    <initialize nbeads='{beads}'>
      <file mode='xyz'> init.xyz </file>
      <cell mode='abc'> [{cell}, {cell}, {cell}] </cell>
    </initialize>
    <forces> <force forcefield='ch4hcbe'> </force> </forces>
    {ensemble}
    <motion mode='instanton'>
      <instanton mode='rate'>
        <alt_out>-1</alt_out>
        <tolerances>
          <energy> {energy} </energy>
          <force> {force} </force>
          <position> {position} </position>
        </tolerances>
        {start}
        <hessian_update>powell</hessian_update>
        <hessian_asr>poly</hessian_asr>
        <hessian_final>true</hessian_final>
        <biggest_step>0.3</biggest_step>
        {hessian}
      </instanton>
    </motion>
  </system>
</simulation>
"""


def write_path(path, names, frames):
    """Positions in atomic units with every digit."""
    with open(path, "w") as out:
        for frame in frames.reshape(len(frames), -1, 3):
            out.write(f"{len(names)}\n")
            out.write(
                f"# CELL(abcABC): {CELL} {CELL} {CELL} 90 90 90 "
                "cell{atomic_unit} Traj: positions{atomic_unit}\n"
            )
            for name, row in zip(names, frame, strict=True):
                out.write(
                    f"{name} " + " ".join(f"{value:.17e}" for value in row) + "\n"
                )


class NotConverged(Exception):
    """i-PI ended without an instanton. `cost` says after how much work."""

    def __init__(self, cost):
        super().__init__(f"i-PI did not converge: {cost}")
        self.cost = cost


class Driver:
    """Runs i-PI and its Fortran driver, and says what a run cost."""

    def __init__(self, root):
        self.root = root
        self.runs = 0

    def run(self, work, count, **fields):
        """One run in `work`. `count` lets the driver log its requests."""
        self.runs += 1
        address = f"h2h_{os.getpid()}_{self.runs}"
        # i-PI goes on from old parts of a Hessian. It writes a FINAL geometry
        # only when it converges, so one of an earlier run must not be left.
        for leftover in (*work.glob("hessian_*.tmp"), *work.glob("*FINAL*")):
            leftover.unlink()
        (work / "input.xml").write_text(
            INPUT.format(address=address, cell=CELL, **fields)
        )
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        began = time.perf_counter()
        with (
            open(work / "log.i-pi", "w") as log,
            open(work / "log.driver", "w") as talk,
        ):
            server = subprocess.Popen(
                [sys.executable, str(self.root / "bin/i-pi"), "input.xml"],
                cwd=work,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            socket = Path(f"/tmp/ipi_{address}")
            while not socket.exists():
                if server.poll() is not None:
                    raise RuntimeError(f"i-PI ended before its socket opened: {work}")
                time.sleep(0.005)
            client = subprocess.Popen(
                [
                    str(self.root / "drivers/f90/driver.x"),
                    "-u",
                    "-a",
                    address,
                    "-m",
                    "ch4hcbe",
                ]
                + (["-v"] if count else []),
                cwd=work,
                stdout=talk,
                stderr=subprocess.STDOUT,
            )
            status = server.wait()
            wall = time.perf_counter() - began
            client.wait()
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        log = (work / "log.i-pi").read_text()
        if status != 0 or "@Exit step" not in log:
            raise RuntimeError(f"i-PI failed (exit {status}): {work}\n{log[-2000:]}")
        cost = {
            "steps": log.count("Instanton optimization STEP"),
            "wall_s": wall,
            "cpu_s": after.ru_utime
            + after.ru_stime
            - before.ru_utime
            - before.ru_stime,
        }
        if count:
            cost["gradients"] = (work / "log.driver").read_text().count("GETFORCE")
        if not any("FINAL" in file.name for file in work.iterdir()):
            tests = [line.strip() for line in log.splitlines() if "@Exit step" in line]
            raise NotConverged(cost | {"last_tests": tests[-3:]})
        return cost


def restart(work):
    """The path, its Hessian and its energies from the RESTART file."""
    from ipi.engine.simulation import Simulation

    simulation = Simulation.load_from_xml(
        open(work / "RESTART"),
        custom_verbosity="quiet",
        request_banner=False,
        read_only=True,
    )
    motion = simulation.syslist[0].motion
    beads = motion.beads
    return {
        "q": np.array(beads.q, dtype=float),
        "m3": np.array(beads.m3[0], dtype=float),
        "m": np.array(beads.m, dtype=float),
        "names": [str(name) for name in beads.names],
        "hessian": np.array(motion.optarrays["hessian"], dtype=float),
        "energy": np.array(motion.optarrays["old_u"], dtype=float).ravel(),
        "force": float(np.abs(motion.optarrays["old_f"]).max()),
    }


def interpolated(state, beads):
    """Path and Hessian of a level on another number of beads."""
    from ipi.utils.nmtransform import nm_rescale

    old, size = state["q"].shape
    scale = nm_rescale(2 * old, 2 * beads)
    ring = np.concatenate((state["q"], state["q"][::-1]))
    blocks = (
        state["hessian"].reshape(size, old, size).transpose(1, 0, 2).reshape(old, -1)
    )
    curvature = np.concatenate((blocks, blocks[::-1]))
    q = scale.b1tob2(ring)[:beads]
    h = scale.b1tob2(curvature)[:beads].reshape(beads, size, size)
    return q, h.transpose(1, 0, 2).reshape(size, -1)


def saddle_terms(saddle, beta, beads):
    """Vibrations of the saddle in a ring of `beads`, the product of its
    moments of inertia and its imaginary frequency."""
    from ipi.utils.hesstools import clean_hessian

    d, _, moments = clean_hessian(
        saddle["hessian"],
        saddle["q"],
        len(saddle["names"]),
        1,
        saddle["m"],
        saddle["m3"][None, :],
        "poly",
        mofi=True,
    )
    vibrations = np.delete(d, 0)
    angles = 4.0 * np.sin(np.arange(beads) * np.pi / beads) ** 2
    link = beta / beads
    ring = -0.5 * np.sum(np.log(angles[None, :] + link**2 * vibrations[:, None]))
    return ring, moments, np.sqrt(-d[0])


def ln_kappa(state, saddle, temperature):
    """ln kappa of a converged ring, with what tells whether it is an instanton."""
    from ipi.engine.motion.instanton import SpringMapper
    from ipi.utils.hesstools import clean_hessian
    from ipi.utils.instools import red2comp
    from ipi.utils.units import unit_to_internal

    beta = 1.0 / (temperature * unit_to_internal("temperature", "kelvin", 1.0))
    half, size = state["q"].shape
    beads = 2 * half
    link = beta / beads
    stiffness = 1.0 / link**2
    atoms = len(state["names"])
    physical = red2comp(state["hessian"], half, atoms)
    even = physical + SpringMapper.spring_hessian(
        atoms, half, state["m3"], stiffness, mode="half"
    )
    odd = even.copy()
    for end in (0, half - 1):
        for i in range(size):
            odd[end * size + i, end * size + i] += 2.0 * state["m3"][i] * stiffness
    masses = np.tile(state["m3"], (half, 1))
    even_values, _, moments = clean_hessian(
        even, state["q"], atoms, half, state["m"], masses, "poly", mofi=True
    )
    odd_values, _ = clean_hessian(
        odd, state["q"], atoms, half, state["m"], masses, "none"
    )
    velocity = int(np.argmin(np.abs(odd_values)))
    values = np.concatenate((even_values, np.delete(odd_values, velocity)))
    # Six external modes and the mode along the path are left out.
    if values.size != beads * size - 7:
        raise RuntimeError(f"{values.size} modes in a ring of {beads} beads")
    ln_q = -np.sum(np.log(link * np.sqrt(np.abs(values)))) + 7.0 * np.log(beads)
    b_n = 2.0 * np.sum(state["m3"] * np.diff(state["q"], axis=0) ** 2)
    action = link * (2.0 * state["energy"].sum() + 0.5 * stiffness * b_n)
    ring, saddle_moments, imaginary = saddle_terms(saddle, beta, beads)
    # The full ring has twice the moments of its half.
    ln_rotation = (
        0.5 * np.log(8.0 * moments / link**3)
        - 3.0 * np.log(beads)
        - 0.5 * np.log(saddle_moments / beta**3)
    )
    return {
        "ln_kappa": float(
            np.log(2.0 * np.pi)
            + 0.5 * np.log(b_n / (2.0 * np.pi * link))
            + ln_rotation
            + ln_q
            - ring
            - action
            + beta * saddle["energy"][0]
        ),
        "negative": int((values < 0.0).sum()),
        "along_path": float(odd_values[velocity]),
        "crossover_K": float(temperature * beta * imaginary / (2.0 * np.pi)),
        "largest_force": state["force"],
    }


def run_ipi(arguments):
    root = arguments.root.resolve()
    sys.path.insert(0, str(root))
    from ipi.utils.messages import verbosity

    verbosity.level = "quiet"
    driver = Driver(root)
    out = open(arguments.output, "w")

    def record(row):
        print(json.dumps(row), file=out, flush=True)

    def level(name, frames, names, hessian=None):
        place = (arguments.work / name).resolve()
        place.mkdir(parents=True, exist_ok=True)
        if hessian is None:
            (place / "init.xyz").write_text(
                (root / EXAMPLE / "TS/init.xyz").read_text()
            )
            return place, ""
        write_path(place / "init.xyz", names, frames)
        np.savetxt(place / "hessian.dat", hessian.reshape(1, -1))
        shape = f"({hessian.shape[0]}, {hessian.shape[1]})"
        return place, f"<hessian mode='file' shape='{shape}'>hessian.dat</hessian>"

    place, _ = level("saddle", None, None)
    cost = driver.run(
        place,
        True,
        beads=1,
        ensemble="",
        energy=1e-12,
        force=1e-9,
        position=1e-7,
        start="<hessian_init>true</hessian_init>",
        hessian="",
    )
    saddle = restart(place)
    record(
        {
            "level": "saddle",
            "energy": float(saddle["energy"][0]),
            "force": saddle["force"],
            **cost,
        }
    )

    energy, force, position = arguments.tolerance
    state = None
    for temperature in arguments.temperature:
        # Each temperature starts from the last level of the one before.
        for half in arguments.half_beads:
            if state is None:
                q, hessian = saddle["q"], saddle["hessian"]
                start = "<delta> 0.1 </delta>\n        <opt>nichols</opt>"
            else:
                q, hessian = interpolated(state, half)
                start = "<opt>nichols</opt>"
            place, stored = level(
                f"{temperature:g}K-{half}", q, saddle["names"], hessian
            )
            fields = dict(
                beads=half,
                ensemble=f"<ensemble> <temperature units='kelvin'>{temperature}</temperature> </ensemble>",
                energy=energy,
                force=force,
                position=position,
                start=start,
                hessian=stored,
            )
            level_of = {"temperature_K": temperature, "half_beads": half}
            try:
                cost = driver.run(place, True, **fields)
            except NotConverged as stop:
                record({"level": "failed", **level_of, **stop.cost})
                continue
            # The driver of the timed runs writes no log.
            timed = [
                driver.run(place, False, **fields) for _ in range(arguments.repeats)
            ]
            for key in ("wall_s", "cpu_s"):
                cost[key] = statistics.median(row[key] for row in timed or [cost])
            state = restart(place)
            record(
                {
                    "level": "ring",
                    **level_of,
                    "tolerance": arguments.tolerance,
                    **cost,
                    **ln_kappa(state, saddle, temperature),
                }
            )


# spectral-instanton

CERTIFIED = "certified"
# Errors of ln kappa in the first table.
LIMITS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
SETTINGS = {
    CERTIFIED: 'strictness = "certified"',
    "direct, target 1e-4": 'strictness = "production"\ntarget = 1e-4',
} | {
    f"interpolated, target {target}": (
        f'strictness = "production"\ndeterminant = "interpolated"\ntarget = {target}'
    )
    for target in ("1e-6", "1e-4", "1e-2", "1e-1")
}
CONFIG = """schema_version = 1
temperatures = [{temperature}]
{setting}
kb_convention = "pre_codata"
uniform = false
bend_integral = false

[system]
name = "H + CH4 CBE"
geometry = "{geometry}"
masses_amu = [1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794]
molecule = true

[pes]
kind = "cbe"
library = "{library}"

[output]
format = "json"
"""


def run_spectral(arguments):
    arguments.work.mkdir(parents=True, exist_ok=True)
    config = arguments.work / "rate.toml"
    out = open(arguments.output, "w")
    for temperature in arguments.temperature:
        for name, setting in SETTINGS.items():
            config.write_text(
                CONFIG.format(
                    temperature=temperature,
                    setting=setting,
                    geometry=GEOMETRY,
                    library=arguments.library.resolve(),
                )
            )
            rows = []
            # The first run fills the caches and is not timed.
            for _ in range(arguments.repeats + 1):
                done = subprocess.run(
                    [
                        str(arguments.program.resolve()),
                        "rate",
                        str(config),
                        "--format",
                        "json",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if done.returncode != 0:
                    raise RuntimeError(
                        f"{temperature:g} K, {name}: {done.stderr.strip()}"
                    )
                rows.append(json.loads(done.stdout)["results"][0])
            row = rows[-1]
            calls = row.get("total_evaluations") or row["evaluations"]
            record = {
                "temperature_K": temperature,
                "setting": name,
                "ln_kappa": row["ln_kappa"],
                "bar": row["stopping_bar"]["total"],
                "forces": calls["forces"],
                "products": calls["hvps"],
                # A product of the Hessian counts as two gradients.
                "gradients": calls["forces"] + 2 * calls["hvps"],
                "wall_s": statistics.median(row["wall_seconds"] for row in rows[1:]),
            }
            print(json.dumps(record), file=out, flush=True)


# Table


def read(path):
    with open(path) as lines:
        return [json.loads(line) for line in lines]


def extrapolated(beads, values):
    """The value from the last two levels and from the last three, or None.

    The polynomial in P^-2 through the levels gives the value of infinitely many
    beads. Two levels remove the P^-2 term of the error, three the P^-4 term too.
    """

    def limit(count):
        if len(values) < count:
            return None
        places = [float(number) ** -2 for number in beads[-count:]]
        return sum(
            value * math.prod(other / (other - own) for other in places if other != own)
            for own, value in zip(places, values[-count:], strict=True)
        )

    return limit(2), limit(3)


def ipi_rows(levels, exact):
    """Cost and errors of every level of one temperature, from the fewest beads."""
    gradients, wall, beads, values = 0, 0.0, [], []
    for level in sorted(levels, key=lambda level: level["half_beads"]):
        gradients += level["gradients"]
        wall += level["wall_s"]
        beads.append(2 * level["half_beads"])
        values.append(level["ln_kappa"])
        errors = [
            None if value is None else value - exact
            for value in (values[-1], *extrapolated(beads, values))
        ]
        yield beads[-1], gradients, wall, errors


def at(levels, temperature):
    """The converged levels of one temperature."""
    return [
        level
        for level in levels
        if level["level"] == "ring" and level["temperature_K"] == temperature
    ]


def cheapest(rows, limit):
    """The row (gradients, error, name) of fewest gradients within `limit`."""
    within = [row for row in rows if row[1] <= limit]
    return min(within, key=lambda row: row[0], default=None)


def shown(value):
    return "" if value is None else f"{value:+.1e}"


def print_cheapest(ladders, spectral, exact):
    print(
        "| T (K) | error | i-PI, by its error | level "
        "| spectral-instanton, by its bar | setting | by its error | setting |"
    )
    print("|---:|---:|---:|---|---:|---|---:|---|")
    for temperature, reference in exact.items():
        rings = [
            (gradients, abs(error), f"{beads} beads, {used}, {name}")
            for name, levels in ladders
            for beads, gradients, _, errors in ipi_rows(
                at(levels, temperature), reference
            )
            for used, error in zip(
                ("one level", "two levels", "three levels"), errors, strict=True
            )
            if error is not None
        ]
        rows = [row for row in spectral if row["temperature_K"] == temperature]
        stated = [(row["gradients"], row["bar"], row["setting"]) for row in rows]
        actual = [
            (row["gradients"], abs(row["ln_kappa"] - reference), row["setting"])
            for row in rows
        ]
        for limit in LIMITS:
            cells = [f"{temperature:g}", f"{limit:.0e}"]
            for row in (cheapest(each, limit) for each in (rings, stated, actual)):
                cells += ["", ""] if row is None else [str(row[0]), row[2]]
            print(f"| {' | '.join(cells)} |")
    print()


def print_ladder(levels, exact):
    print(
        "| T (K) | beads | gradients | wall (s) | error | from two levels | from three |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for temperature, reference in exact.items():
        for beads, gradients, wall, errors in ipi_rows(
            at(levels, temperature), reference
        ):
            cells = " | ".join(shown(error) for error in errors)
            print(f"| {temperature:g} | {beads} | {gradients} | {wall:.1f} | {cells} |")
    print()
    for level in levels:
        if level["level"] == "failed":
            print(
                f"i-PI did not converge at {level['temperature_K']:g} K with "
                f"{2 * level['half_beads']} beads in {level['steps']} steps and "
                f"{level['gradients']} gradients, which are not added.\n"
            )


def print_table(arguments):
    spectral = read(arguments.spectral)
    ladders = [(path.stem, read(path)) for path in arguments.ipi]
    exact = {
        row["temperature_K"]: row["ln_kappa"]
        for row in spectral
        if row["setting"] == CERTIFIED
    }
    print_cheapest(ladders, spectral, exact)
    for name, levels in ladders:
        tolerances = {
            ", ".join(f"{value:g}" for value in level["tolerance"])
            for level in levels
            if level["level"] == "ring"
        }
        first = 2 * min(
            level["half_beads"] for level in levels if "half_beads" in level
        )
        print(
            f"i-PI, {name}: {first} beads in the first level, "
            f"tolerances {'; '.join(sorted(tolerances))}\n"
        )
        print_ladder(levels, exact)
    print("| T (K) | setting | gradients | wall (s) | error | stated bar |")
    print("|---:|---|---:|---:|---:|---:|")
    for row in spectral:
        error = row["ln_kappa"] - exact[row["temperature_K"]]
        print(
            f"| {row['temperature_K']:g} | {row['setting']} | {row['gradients']} "
            f"| {row['wall_s']:.2f} | {shown(error)} | {row['bar']:.1e} |"
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)

    ipi = commands.add_parser("ipi", help="run the ladder of i-PI")
    ipi.add_argument("root", type=Path, help="i-PI 3.3.1 with a built Fortran driver")
    ipi.add_argument("work", type=Path)
    ipi.add_argument("output", type=Path)
    ipi.add_argument("--temperature", type=float, nargs="+", default=TEMPERATURES)
    ipi.add_argument("--half-beads", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    ipi.add_argument(
        "--tolerance",
        type=float,
        nargs=3,
        default=[1e-7, 1e-7, 1e-4],
        metavar=("ENERGY", "FORCE", "POSITION"),
    )
    ipi.add_argument("--repeats", type=int, default=1, help="timed runs of a level")
    ipi.set_defaults(run=run_ipi)

    spectral = commands.add_parser("spectral", help="run spectral-instanton")
    spectral.add_argument("program", type=Path)
    spectral.add_argument("library", type=Path, help="libcbe.so")
    spectral.add_argument("work", type=Path)
    spectral.add_argument("output", type=Path)
    spectral.add_argument("--temperature", type=float, nargs="+", default=TEMPERATURES)
    spectral.add_argument("--repeats", type=int, default=5, help="timed runs of a rate")
    spectral.set_defaults(run=run_spectral)

    table = commands.add_parser("table", help="print both as Markdown")
    table.add_argument("spectral", type=Path)
    table.add_argument("ipi", type=Path, nargs="+", help="one file per ladder")
    table.set_defaults(run=print_table)

    arguments = parser.parse_args()
    arguments.run(arguments)


if __name__ == "__main__":
    main()

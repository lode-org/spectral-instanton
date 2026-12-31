#!/usr/bin/env python3
"""Run canonical rgflux PAFI on deposited real-system instanton paths."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


TEMPERATURES = (250, 200, 150, 100)
ANGSTROM_TO_BOHR = 1.8897261258369282
RGFLUX_REVISION = "4b44961f48522ea4211522842ae74c01657f8429"
KB_HARTREE_PER_KELVIN = 3.166811563455607e-6
INSTANTON_KAPPA = {
    250: 11.288820541858824,
    200: 17.61769291275569,
    150: 57.02764189793841,
    100: 726.29899,
}
PRODUCTION_COSINES = {250: 8, 200: 16, 150: 16, 100: 64}
AMU = 1822.8885
LEVELS = (
    ("p9-a", 9, 4, 32, 0x50414649),
    ("p9-b", 9, 4, 32, 0x5041464A),
    ("p17", 17, 4, 32, 0x50414649),
)


@dataclass
class SystemCase:
    name: str
    temperature: float
    masses: np.ndarray
    full_orbit: np.ndarray
    reaction_path: list[np.ndarray]
    production_cosines: int
    baseline_kappa: float | None
    reference_kappa: float | None
    backend: tuple[str, ...]
    envelope_mapping: str


def read_xyz(path: Path) -> tuple[list[str], list[np.ndarray]]:
    lines = path.read_text().splitlines()
    symbols: list[str] = []
    frames: list[np.ndarray] = []
    index = 0
    while index < len(lines):
        atoms = int(lines[index])
        rows = [line.split() for line in lines[index + 2 : index + 2 + atoms]]
        if not symbols:
            symbols = [row[0] for row in rows]
        frames.append(
            np.asarray([[float(value) for value in row[1:4]] for row in rows])
            * ANGSTROM_TO_BOHR
        )
        index += atoms + 2
    return symbols, frames


def resample_path(frames: list[np.ndarray], masses: np.ndarray, count: int) -> np.ndarray:
    flattened = np.asarray([frame.reshape(-1) for frame in frames])
    widths = np.sqrt(np.sum(masses * np.diff(flattened, axis=0) ** 2, axis=1))
    arcs = np.concatenate(([0.0], np.cumsum(widths)))
    targets = np.linspace(0.0, arcs[-1], count)
    result = np.empty((count, flattened.shape[1]))
    for column in range(flattened.shape[1]):
        result[:, column] = np.interp(targets, arcs, flattened[:, column])
    return result


def malonaldehyde_case(
    data: Path, surface_dir: Path, temperature: int, masses: np.ndarray
) -> SystemCase:
    _, minimum_frames = read_xyz(data / "minimum.xyz")
    matches = list(data.glob(f"instanton_{temperature}K_half_orbit_cc*.xyz"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one {temperature} K half-orbit")
    _, orbit = read_xyz(matches[0])
    saddle_index = len(orbit) // 2
    reactant_to_saddle = [minimum_frames[0], *reversed(orbit[saddle_index:])]
    return SystemCase(
        name="malonaldehyde",
        temperature=float(temperature),
        masses=masses,
        full_orbit=np.asarray([frame.reshape(-1) for frame in orbit]),
        reaction_path=reactant_to_saddle,
        production_cosines=PRODUCTION_COSINES[temperature],
        baseline_kappa=INSTANTON_KAPPA[temperature],
        reference_kappa=INSTANTON_KAPPA[100] if temperature == 100 else None,
        backend=(
            "server",
            str(surface_dir),
            "pes_gfn2",
        ),
        envelope_mapping="nearest_symmetric",
    )


def coefficient_orbit(path: Path, points: int = 129) -> np.ndarray:
    coefficients = np.load(path)
    theta = np.linspace(0.0, np.pi, points)
    return np.cos(np.outer(theta, np.arange(coefficients.shape[0]))) @ coefficients


def cbe_case(orbit_path: Path, engine_library: Path) -> SystemCase:
    orbit = coefficient_orbit(orbit_path)
    midpoint = len(orbit) // 2
    atom_masses = np.asarray([1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794])
    masses = np.repeat(atom_masses * AMU, 3)
    return SystemCase(
        name="H+CH4",
        temperature=300.0,
        masses=masses,
        full_orbit=orbit,
        reaction_path=[row.reshape(-1, 3) for row in orbit[: midpoint + 1]],
        production_cosines=16,
        baseline_kappa=9.7126498,
        reference_kappa=9.7126498,
        backend=("engine", str(engine_library), "ch52008", "1,6,1,1,1,1"),
        envelope_mapping="phase",
    )


def h2_case(data: Path, engine_library: Path) -> SystemCase:
    _, frames = read_xyz(data / "ipi/lsth-310.30K/inst.instanton_FINAL_20.xyz")
    orbit = np.asarray([frame.reshape(-1) for frame in frames])
    midpoint = len(orbit) // 2
    masses = np.repeat(np.asarray([1.00782503224] * 3) * AMU, 3)
    return SystemCase(
        name="H+H2",
        temperature=310.295696,
        masses=masses,
        full_orbit=orbit,
        reaction_path=frames[: midpoint + 1],
        production_cosines=64,
        baseline_kappa=None,
        reference_kappa=None,
        backend=("engine", str(engine_library), "h3lsth", "1,1,1"),
        envelope_mapping="phase",
    )


def project_to_path(point: np.ndarray, images: np.ndarray, masses: np.ndarray) -> float:
    widths = np.sqrt(np.sum(masses * np.diff(images, axis=0) ** 2, axis=1))
    arcs = np.concatenate(([0.0], np.cumsum(widths)))
    best_distance = float("inf")
    best_arc = 0.0
    for index, width in enumerate(widths):
        direction = images[index + 1] - images[index]
        denominator = float(np.sum(masses * direction**2))
        fraction = float(np.sum(masses * (point - images[index]) * direction) / denominator)
        fraction = min(1.0, max(0.0, fraction))
        projected = images[index] + fraction * direction
        distance = float(np.sum(masses * (point - projected) ** 2))
        if distance < best_distance:
            best_distance = distance
            best_arc = arcs[index] + fraction * width
    return best_arc


def envelope_errors(
    full_orbit: np.ndarray,
    production_cosines: int,
    temperature: float,
    images: np.ndarray,
    masses: np.ndarray,
    profile_arcs: np.ndarray,
    transverse: np.ndarray,
    mapping: str,
) -> tuple[int, float, float]:
    coordinates = full_orbit
    midpoint = len(coordinates) // 2
    if mapping == "phase":
        mapped_arcs = [
            profile_arcs[-1]
            * (
                1.0
                - abs(index - midpoint)
                / (midpoint if index <= midpoint else len(coordinates) - 1 - midpoint)
            )
            for index in range(len(coordinates))
        ]
    else:
        mapped_arcs = []
        for index in range(len(coordinates)):
            symmetric_index = min(
                len(coordinates) - 1, midpoint + abs(index - midpoint)
            )
            mapped_arcs.append(
                project_to_path(coordinates[symmetric_index], images, masses)
            )
    mapped_delta = np.interp(mapped_arcs, profile_arcs, transverse)
    beta = 1.0 / (KB_HARTREE_PER_KELVIN * temperature)
    amplitude = np.exp(-0.5 * beta * (mapped_delta - mapped_delta[-1]))

    half_cosines = production_cosines // 2
    theta = np.linspace(0.0, np.pi, len(coordinates))
    design = np.cos(np.outer(theta, np.arange(half_cosines)))
    plain_coefficients = np.linalg.lstsq(design, coordinates, rcond=None)[0]
    plain = design @ plain_coefficients
    shaped_coefficients = np.linalg.lstsq(
        design, coordinates / amplitude[:, None], rcond=None
    )[0]
    shaped = amplitude[:, None] * (design @ shaped_coefficients)
    plain_error = float(np.max(np.linalg.norm(plain - coordinates, axis=1)))
    shaped_error = float(np.max(np.linalg.norm(shaped - coordinates, axis=1)))
    return half_cosines, plain_error, shaped_error


def write_input(path: Path, masses: np.ndarray, images: np.ndarray) -> None:
    with path.open("w") as handle:
        handle.write("\t".join(f"{value:.17e}" for value in masses) + "\n")
        for image in images:
            handle.write("\t".join(f"{value:.17e}" for value in image) + "\n")


def manifest_text(driver: Path) -> str:
    return f"""[package]
name = "pafi-real-system"
version = "0.0.0"
edition = "2024"

[[bin]]
name = "pafi-real-system"
path = {str(driver)!r}

[dependencies]
ndarray = "0.17"
rgflux = {{ git = "https://github.com/OmniPotentRPC/rgflux", rev = "{RGFLUX_REVISION}" }}
rgpot-core = {{ git = "https://github.com/OmniPotentRPC/rgpot", rev = "39487a20526b6bfd8a10e754c569ec7ffcf41cc6", features = ["engine"] }}
"""


def run_profile(
    manifest: Path,
    input_path: Path,
    force_server: Path,
    case: SystemCase,
    burn_in: int,
    samples: int,
    seed: int,
) -> subprocess.CompletedProcess[str]:
    command = [
        "cargo",
        "+1.91.1",
        "run",
        "--release",
        "--quiet",
        "--manifest-path",
        str(manifest),
        "--",
        "--temperature",
        str(case.temperature),
        "--path",
        str(input_path),
        "--burn-in",
        str(burn_in),
        "--samples",
        str(samples),
        "--seed",
        str(seed),
    ]
    if case.backend[0] == "server":
        separator = "\x1f"
        server_args = separator.join(
            (
                str(force_server),
                "--surface-dir",
                case.backend[1],
                "--module",
                case.backend[2],
            )
        )
        command.extend(
            ("--server-command", sys.executable, "--server-args", server_args)
        )
    else:
        command.extend(
            (
                "--engine-library",
                case.backend[1],
                "--surface-id",
                case.backend[2],
                "--atomic-numbers",
                case.backend[3],
            )
        )
    environment = os.environ.copy()
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        environment[variable] = "1"
    environment.setdefault(
        "CARGO_TARGET_DIR", str(Path(tempfile.gettempdir()) / "pafi-real-target")
    )
    return subprocess.run(command, text=True, capture_output=True, env=environment)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--malonaldehyde-dir", type=Path, required=True)
    parser.add_argument("--cbe-orbit", type=Path, required=True)
    parser.add_argument("--h2-dir", type=Path, required=True)
    parser.add_argument("--engine-library", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("logs"))
    parser.add_argument(
        "--systems",
        default="malonaldehyde,H+CH4,H+H2",
        help="comma-separated subset",
    )
    args = parser.parse_args()

    source = args.malonaldehyde_dir.resolve()
    data = source / "data"
    surface_dir = source / "scripts"
    sys.path.insert(0, str(surface_dir))
    from pes_gfn2 import MASSES  # pylint: disable=import-outside-toplevel

    root = Path(__file__).resolve().parents[1]
    driver = root / "scripts" / "pafi_real_system.rs"
    force_server = root / "scripts" / "pafi_force_server.py"
    cases = [
        malonaldehyde_case(data, surface_dir, temperature, MASSES)
        for temperature in TEMPERATURES
    ]
    cases.extend(
        (
            cbe_case(args.cbe_orbit.resolve(), args.engine_library.resolve()),
            h2_case(args.h2_dir.resolve(), args.engine_library.resolve()),
        )
    )
    requested = set(args.systems.split(","))
    cases = [case for case in cases if case.name in requested]
    summaries: list[dict[str, str]] = []
    planes: list[list[str]] = []

    with tempfile.TemporaryDirectory(prefix="pafi-real-") as temporary:
        work = Path(temporary)
        manifest = work / "Cargo.toml"
        manifest.write_text(manifest_text(driver))
        for case in cases:
            for level, plane_count, burn_in, samples, seed in LEVELS:
                input_path = work / f"{case.name}-{case.temperature}-{level}.tsv"
                images = resample_path(case.reaction_path, case.masses, plane_count)
                write_input(input_path, case.masses, images)
                result = run_profile(
                    manifest,
                    input_path,
                    force_server,
                    case,
                    burn_in,
                    samples,
                    seed,
                )
                base = {
                    "system": case.name,
                    "temperature_K": f"{case.temperature:.8f}",
                    "level": level,
                    "planes": str(plane_count),
                    "burn_in_steps": str(burn_in),
                    "sample_steps": str(samples),
                    "seed": str(seed),
                    "baseline_kappa": (
                        f"{case.baseline_kappa:.17e}"
                        if case.baseline_kappa is not None
                        else ""
                    ),
                    "reference_kappa": (
                        f"{case.reference_kappa:.17e}"
                        if case.reference_kappa is not None
                        else ""
                    ),
                }
                if result.returncode != 0:
                    detail = (
                        result.stderr.strip().splitlines()[-1]
                        if result.stderr.strip()
                        else ""
                    )
                    summaries.append({**base, "status": "refused", "detail": detail})
                    continue
                summary_fields: list[str] | None = None
                level_planes: list[list[str]] = []
                for line in result.stdout.splitlines():
                    fields = line.split("\t")
                    if fields[0] == "summary":
                        summary_fields = fields
                    elif fields[0] == "plane":
                        level_planes.append(
                            [case.name, level, str(seed), *fields[1:]]
                        )
                if summary_fields is None:
                    raise RuntimeError("canonical PAFI driver returned no summary")
                planes.extend(level_planes)
                profile_arcs = np.asarray([float(row[5]) for row in level_planes])
                transverse = np.asarray([float(row[9]) for row in level_planes])
                half_cosines, plain_error, shaped_error = envelope_errors(
                    case.full_orbit,
                    case.production_cosines,
                    case.temperature,
                    images,
                    case.masses,
                    profile_arcs,
                    transverse,
                    case.envelope_mapping,
                )
                correction = float(summary_fields[9])
                corrected = (
                    case.baseline_kappa * np.exp(correction)
                    if case.baseline_kappa is not None
                    else None
                )
                summaries.append(
                    {
                        **base,
                        "status": "completed",
                        "barrier_Ha": summary_fields[6],
                        "barrier_standard_error_Ha": summary_fields[7],
                        "dividing_plane": summary_fields[8],
                        "prefactor_log_correction": summary_fields[9],
                        "prefactor_log_bar": (
                            f"{float(summary_fields[7]) / (KB_HARTREE_PER_KELVIN * case.temperature):.17e}"
                        ),
                        "envelope_min": summary_fields[10],
                        "envelope_max": summary_fields[11],
                        "corrected_kappa": (
                            f"{corrected:.17e}" if corrected is not None else ""
                        ),
                        "half_cosines": str(half_cosines),
                        "plain_max_error_bohr": f"{plain_error:.17e}",
                        "pafi_max_error_bohr": f"{shaped_error:.17e}",
                        "detail": "completed",
                    }
                )

    convergence: list[dict[str, str]] = []
    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for row in summaries:
        if row["status"] == "completed":
            grouped.setdefault(
                (row["system"], row["temperature_K"]), {}
            )[row["level"]] = row
    for (system, temperature), levels in grouped.items():
        required_levels = {"p9-a", "p9-b", "p17"}
        if set(levels) != required_levels:
            convergence.append(
                {
                    "system": system,
                    "temperature_K": temperature,
                    "status": "incomplete",
                    "detail": "one or more convergence levels refused",
                }
            )
            continue
        coarse_a = levels["p9-a"]
        coarse_b = levels["p9-b"]
        previous = levels["p9-b"]
        final = levels["p17"]
        correction = float(final["prefactor_log_correction"])
        sampling_shift = abs(
            float(coarse_b["prefactor_log_correction"])
            - float(coarse_a["prefactor_log_correction"])
        )
        plane_shift = abs(
            correction - float(previous["prefactor_log_correction"])
        )
        summed_bars = sum(
            float(levels[level]["prefactor_log_bar"])
            for level in ("p9-a", "p9-b", "p17")
        )
        convergence_bound = sampling_shift + plane_shift + summed_bars
        lower = correction - convergence_bound
        upper = correction + convergence_bound
        ratios = [
            float(row["pafi_max_error_bohr"])
            / float(row["plain_max_error_bohr"])
            for row in levels.values()
        ]
        numerical_floor = max(
            max(
                float(row["pafi_max_error_bohr"]),
                float(row["plain_max_error_bohr"]),
            )
            for row in levels.values()
        ) < 1.0e-12
        envelope_verdict = (
            "inconclusive"
            if numerical_floor
            else (
                "negative"
                if min(ratios) > 1.0
                else ("positive" if max(ratios) < 1.0 else "inconclusive")
            )
        )
        baseline = float(final["baseline_kappa"]) if final["baseline_kappa"] else None
        reference = (
            float(final["reference_kappa"]) if final["reference_kappa"] else None
        )
        prefactor_verdict = "unscored"
        corrected_lower = ""
        corrected_upper = ""
        if baseline is not None:
            corrected_lower = f"{baseline * np.exp(lower):.17e}"
            corrected_upper = f"{baseline * np.exp(upper):.17e}"
        if baseline is not None and reference is not None:
            baseline_error = abs(baseline - reference)
            matching_log = np.log(reference / baseline)
            nearest_log = min(max(matching_log, lower), upper)
            nearest_corrected_error = abs(
                baseline * np.exp(nearest_log) - reference
            )
            prefactor_verdict = (
                "negative"
                if nearest_corrected_error > baseline_error
                else "inconclusive"
            )
        convergence.append(
            {
                "system": system,
                "temperature_K": temperature,
                "status": "bounded_observed_refinement",
                "final_level": "p17",
                "prefactor_log_correction": f"{correction:.17e}",
                "sampling_shift": f"{sampling_shift:.17e}",
                "plane_shift": f"{plane_shift:.17e}",
                "summed_log_bars": f"{summed_bars:.17e}",
                "combined_log_bound": f"{convergence_bound:.17e}",
                "log_interval_low": f"{lower:.17e}",
                "log_interval_high": f"{upper:.17e}",
                "corrected_kappa_low": corrected_lower,
                "corrected_kappa_high": corrected_upper,
                "minimum_envelope_error_ratio": f"{min(ratios):.17e}",
                "maximum_envelope_error_ratio": f"{max(ratios):.17e}",
                "envelope_verdict": envelope_verdict,
                "prefactor_verdict": prefactor_verdict,
                "detail": (
                    "bound is the independent-seed p9 shift plus the "
                    "p9-to-p17 plane shift plus all three reported Monte "
                    "Carlo bars"
                    + (
                        "; envelope errors are below 1e-12 bohr"
                        if numerical_floor
                        else ""
                    )
                ),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "pafi-real-system-runs.tsv").open("w", newline="") as handle:
        fieldnames = (
            "system",
            "temperature_K",
            "status",
            "level",
            "planes",
            "burn_in_steps",
            "sample_steps",
            "seed",
            "barrier_Ha",
            "barrier_standard_error_Ha",
            "dividing_plane",
            "prefactor_log_correction",
            "prefactor_log_bar",
            "envelope_min",
            "envelope_max",
            "baseline_kappa",
            "corrected_kappa",
            "reference_kappa",
            "half_cosines",
            "plain_max_error_bohr",
            "pafi_max_error_bohr",
            "detail",
        )
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(summaries)
    with (args.output_dir / "pafi-real-system-convergence.tsv").open(
        "w", newline=""
    ) as handle:
        fieldnames = (
            "system",
            "temperature_K",
            "status",
            "final_level",
            "prefactor_log_correction",
            "sampling_shift",
            "plane_shift",
            "summed_log_bars",
            "combined_log_bound",
            "log_interval_low",
            "log_interval_high",
            "corrected_kappa_low",
            "corrected_kappa_high",
            "minimum_envelope_error_ratio",
            "maximum_envelope_error_ratio",
            "envelope_verdict",
            "prefactor_verdict",
            "detail",
        )
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(convergence)
    with (args.output_dir / "pafi-real-system-profiles.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(
            (
                "system",
                "level",
                "seed",
                "temperature_K",
                "plane",
                "arc_length",
                "potential_from_reactant_Ha",
                "free_energy_from_reactant_Ha",
                "free_energy_standard_error_Ha",
                "transverse_free_energy_Ha",
            )
        )
        writer.writerows(planes)


if __name__ == "__main__":
    main()

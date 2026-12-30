#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml>=6"]
# ///
"""Print the cargo steps of GitHub workflows as input for ci.sbatch.

Each step becomes one `si_step JOB NAME DIRECTORY` call that reads the script
of the step, so a cluster job runs the commands that the CI runs and the
workflow files stay their only owners. JOB is the name of the workflow file
without its suffix, a slash and the job.

A step counts when a line of its script starts with `cargo`. A step that
installs software is left out. `if:` conditions are not evaluated. A step
that still holds a `${{ ... }}` expression once the matrix is filled in is
named in a comment and left out.
"""

from __future__ import annotations

import argparse
import itertools
import pathlib
import re
import shlex
import sys

import yaml

INSTALLERS = ("sudo ", "apt-get ", "rustup ", "curl ")
# Colour codes in a log file hide the lines that a summary looks for.
PRESENTATION_ENV = {"CARGO_TERM_COLOR"}
MATRIX_RE = re.compile(r"\$\{\{\s*matrix\.([A-Za-z0-9_-]+)\s*\}\}")
END = "SI_STEP"


def fill(text: str, values: dict[str, str]) -> str:
    """Replace each `${{ matrix.KEY }}` that `values` knows."""
    return MATRIX_RE.sub(lambda m: values.get(m.group(1), m.group(0)), text)


def combinations(job: dict, only: dict[str, set[str]]) -> list[dict[str, str]]:
    """Return the matrix combinations of a job, kept to the values in `only`."""
    matrix = (job.get("strategy") or {}).get("matrix") or {}
    if "include" in matrix or "exclude" in matrix:
        raise SystemExit("a matrix with include or exclude is not supported")
    keys = list(matrix)
    rows = []
    for combo in itertools.product(*(matrix[key] for key in keys)):
        row = {key: str(value) for key, value in zip(keys, combo)}
        if all(row[key] in allowed for key, allowed in only.items() if key in row):
            rows.append(row)
    return rows


def steps_of(stem: str, workflow: dict, args: argparse.Namespace) -> list[str]:
    """Return the lines of the step file for the workflow in the file `stem`."""
    only: dict[str, set[str]] = {}
    for item in args.matrix:
        key, _, value = item.partition("=")
        only.setdefault(key, set()).add(value)
    out: list[str] = []
    for job_id, job in workflow["jobs"].items():
        if args.job and job_id not in args.job:
            continue
        if job_id in args.skip_job:
            continue
        for values in combinations(job, only):
            label = f"{stem}/{job_id}" + (
                ":" + ",".join(values.values()) if values else ""
            )
            job_dir = ((job.get("defaults") or {}).get("run") or {}).get(
                "working-directory", "."
            )
            for step in job.get("steps") or []:
                script = step.get("run")
                if not script:
                    continue
                lines = [line.strip() for line in script.splitlines()]
                if not any(line.startswith("cargo ") for line in lines):
                    continue
                if any(line.startswith(INSTALLERS) for line in lines):
                    continue
                name = fill(step.get("name", lines[0]), values)
                script = fill(script, values).rstrip("\n")
                if "${{" in script:
                    out.append(f"# left out, it needs an expression: {label} / {name}")
                    continue
                if END in script.splitlines():
                    raise SystemExit(f"{label} / {name}: a line of the script is {END}")
                env = {
                    **(workflow.get("env") or {}),
                    **(job.get("env") or {}),
                    **(step.get("env") or {}),
                }
                directory = fill(step.get("working-directory", job_dir), values)
                out.append(
                    "si_step "
                    + " ".join(shlex.quote(word) for word in (label, name, directory))
                    + f" <<'{END}'"
                )
                out.extend(
                    f"export {key}={shlex.quote(fill(str(value), values))}"
                    for key, value in env.items()
                    if key not in PRESENTATION_ENV
                )
                out.append(script)
                out.append(END)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "workflow", type=pathlib.Path, nargs="+", help="a workflow file; may repeat"
    )
    parser.add_argument(
        "--job", action="append", default=[], help="keep this job; may repeat"
    )
    parser.add_argument(
        "--skip-job", action="append", default=[], help="drop this job; may repeat"
    )
    parser.add_argument(
        "--matrix",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="keep this value of a matrix key; may repeat",
    )
    args = parser.parse_args()
    workflows = [
        (path, yaml.safe_load(path.read_text(encoding="utf-8")))
        for path in args.workflow
    ]
    names = ", ".join(path.name for path, _ in workflows)
    known = {job for _, workflow in workflows for job in workflow["jobs"]}
    unknown = (set(args.job) | set(args.skip_job)) - known
    if unknown:
        parser.error(f"no such job in {names}: {', '.join(sorted(unknown))}")
    lines = []
    for path, workflow in workflows:
        lines.append(f"# The cargo steps of {path.name}.")
        lines.extend(steps_of(path.stem, workflow, args))
    if not any(line.startswith("si_step ") for line in lines):
        parser.error("the selection holds no cargo step")
    print("# Written by ci-steps.py.")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

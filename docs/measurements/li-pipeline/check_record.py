#!/usr/bin/env python3
"""Check the closed LI-pipeline record.

Counter rows are ``CallCounter`` output. At the base revision of the record
``product_jacobian_matvec`` evaluates one directional product per node and then
calls ``counter.add(nodes, 2)``, which increments ``energy``, ``gradient``, and
``hessian`` together. Adding ``gradient`` and ``hessian`` counts those products
twice.

Primitive totals are the sums of the per-row ``geom`` and ``prod`` columns in
the recount files. Those columns are snapshots of ``CbePes`` entry points from
``recount.patch`` applied to the li-pipeline-1 kit. This script adds the
columns. It does not call a potential, and it does not compare the sums with
a table of constants.
"""

from decimal import Decimal
from pathlib import Path
import math
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MAX_GAP = Decimal("0.000001131122")
MAX_GAP_T = "300"
REFEREE_150 = Decimal("11.45022621209")
REFEREE_100 = Decimal("28.543903951198")


def load(name):
    lines = (DATA / name).read_text().splitlines()
    blas = lines[0].split("\t")[1]
    header = lines[1].split("\t")
    rows = []
    for line in lines[2:]:
        if not line or line.startswith("summary"):
            continue
        fields = line.split("\t")
        if len(fields) != len(header):
            raise SystemExit(f"{name}: row width {len(fields)}")
        rows.append(dict(zip(header, fields)))
    return blas, rows


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def scientific_2(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def identical(rows, label):
    seen = {}
    for row in rows:
        key = (row["arm"], row["system"], row["T"])
        payload = (
            row["ln_kappa"],
            row["bar"],
            row["forces"],
            row["hvps"],
            row["saddle_hvps"],
            row["energies"],
            row["status"],
        )
        previous = seen.get(key)
        if previous is None:
            seen[key] = payload
        else:
            require(previous == payload, f"{label} {key} differs across repetitions")
    return seen


def counter_sum(seen, arm):
    total = 0
    for (row_arm, _system, temperature), payload in seen.items():
        if row_arm != arm or temperature == "0":
            continue
        _ln, _bar, forces, hvps, _saddle, _energies, _status = payload
        total += int(forces) + int(hvps)
    return total


def family(seen, label):
    payload = seen.get(("li-family", "hch4", "0"))
    require(payload is not None, f"{label} has no LI family row")
    _ln, _bar, forces, hvps, saddle, energies, status = payload
    require(forces == "73688", f"{label} family gradients {forces}")
    require(hvps == "0", f"{label} family hvps {hvps}")
    require(saddle == "13", f"{label} family products {saddle}")
    require(energies == "2188", f"{label} family energies {energies}")
    require(status == "paths 10", f"{label} family status {status}")
    return int(forces) + int(energies)


def ln_gap(seen, label):
    largest = None
    for (arm, _system, temperature), payload in seen.items():
        if arm != "li":
            continue
        cold = seen[("cold", "hch4", temperature)]
        gap = Decimal(payload[0]) - Decimal(cold[0])
        if largest is None or abs(gap) > abs(largest[0]):
            largest = (gap, temperature)
    require(largest == (MAX_GAP, MAX_GAP_T), f"{label} max LI/cold gap {largest}")


def referee_digits(seen, label):
    gap_150 = Decimal(seen[("cold", "hch4", "150")][0]) - REFEREE_150
    gap_100 = Decimal(seen[("cold", "hch4", "100")][0]) - REFEREE_100
    cold_300 = Decimal(seen[("cold", "hch4", "300")][0])
    ipi_gap = Decimal(str(math.log(9.7126498))) - cold_300
    require(scientific_2(gap_150) == "3.34e-5", f"{label} 150 K offset {gap_150}")
    require(scientific_2(gap_100) == "6.52e-5", f"{label} 100 K offset {gap_100}")
    require(scientific_2(ipi_gap) == "2.28e-5", f"{label} 300 K i-PI offset {ipi_gap}")


def primitive_totals(rows):
    totals = {"cold": 0, "continuation": 0, "li": 0}
    geoms = {"cold": 0, "continuation": 0, "li": 0}
    prods = {"cold": 0, "continuation": 0, "li": 0}
    for row in rows:
        arm = "li" if row["arm"] == "li-family" else row["arm"]
        require(arm in totals, f"unexpected arm {row['arm']}")
        geom = int(row["geom"])
        prod = int(row["prod"])
        geoms[arm] += geom
        prods[arm] += prod
        totals[arm] += geom + prod
    return totals, geoms, prods


def same_counter_row(archive, recount_row):
    key = (recount_row["arm"], recount_row["system"], recount_row["T"])
    payload = archive[key]
    require(payload[0] == recount_row["ln_kappa"], f"{key} ln kappa")
    require(payload[2] == recount_row["forces"], f"{key} forces")
    require(payload[3] == recount_row["hvps"], f"{key} hvps")
    require(payload[6] == recount_row["status"], f"{key} status")


def recount(name, blas, archive):
    got_blas, rows = load(name)
    require(got_blas == blas, f"{name} blas {got_blas}")
    require("geom" in rows[0] and "prod" in rows[0], f"{name} has no per-row primitives")
    require(len(rows) == 16, f"{name} has {len(rows)} rows")
    for row in rows:
        same_counter_row(archive, row)
        if row["arm"] == "cold":
            require(
                int(row["geom"]) + int(row["prod"]) == int(row["forces"]) + int(row["hvps"]),
                f"{name} cold {row['T']} primitives differ from its counter",
            )
    totals, geoms, prods = primitive_totals(rows)
    cold_counters = counter_sum(archive, "cold")
    require(totals["cold"] == cold_counters, f"{name} cold primitives {totals['cold']} counters {cold_counters}")
    continuation_counters = counter_sum(archive, "continuation")
    li_counters = counter_sum(archive, "li") + 73688
    require(totals["continuation"] < continuation_counters, f"{name} continuation was not double-counted")
    require(totals["li"] < li_counters, f"{name} LI was not double-counted")
    require(
        totals["li"] > totals["cold"] and totals["li"] > totals["continuation"],
        f"{name} LI does not lose to both: {totals}",
    )
    return totals, geoms, prods


def proton(name):
    _blas, rows = load(name)
    seen = identical(rows, name)
    family_row = seen[("li-family", "proton", "0")]
    require(family_row[2] == "500081", f"{name} family gradients")
    require(family_row[6] == "paths 24", f"{name} did not record the 24-path cap")
    for temperature in ("150", "100", "50"):
        row = seen[("li", "proton", temperature)]
        require(row[0] == "-", f"{name} {temperature} K LI row has an ln kappa value")
        require(row[6].startswith("orbit-index-1"), f"{name} {temperature} K status {row[6]}")
        continuation = seen[("continuation", "proton", temperature)]
        require(continuation[0] == "-", f"{name} {temperature} K continuation row has an ln kappa value")


def cbe(name):
    _blas, rows = load(name)
    require(len(rows) == 4, f"{name} row count")
    for row in rows:
        if row["arm"] == "cold":
            require(row["status"] == "index", f"{name} cold {row['T']} status {row['status']}")
        elif row["arm"] == "li":
            require(row["status"] == "runtime", f"{name} LI {row['T']} status {row['status']}")
        else:
            raise SystemExit(f"{name} unexpected arm {row['arm']}")


def main():
    archived = {}
    for name, blas in (("hch4-openblas.tsv", "openblas"), ("hch4-netlib.tsv", "netlib")):
        got_blas, rows = load(name)
        require(got_blas == blas, f"{name} blas line {got_blas}")
        require(len(rows) == 96, f"{name} has {len(rows)} rows")
        seen = identical(rows, name)
        require(counter_sum(seen, "cold") == 115682, f"{name} cold counter sum")
        continuation = 211248 if blas == "openblas" else 212535
        require(counter_sum(seen, "continuation") == continuation, f"{name} continuation counter sum")
        require(counter_sum(seen, "li") + 73688 == 165841, f"{name} LI counter sum")
        require(family(seen, name) == 75876, f"{name} family geometries")
        ln_gap(seen, name)
        referee_digits(seen, name)
        archived[blas] = seen
    derived = {}
    for name, blas in (("recount-openblas.tsv", "openblas"), ("recount-netlib.tsv", "netlib")):
        derived[blas] = recount(name, blas, archived[blas])
    proton("proton-openblas.tsv")
    proton("proton-netlib.tsv")
    cbe("cbe-index-openblas.tsv")
    cbe("cbe-index-netlib.tsv")
    for blas, (totals, geoms, prods) in derived.items():
        print(
            f"{blas} primitives cold {totals['cold']} continuation {totals['continuation']} li {totals['li']}"
            f" geom {geoms['cold']} {geoms['continuation']} {geoms['li']}"
            f" prod {prods['cold']} {prods['continuation']} {prods['li']}"
        )
    print("max LI/cold ln difference 1.131122e-6 at 300 K")
    print("150 K referee offset rounds to 3.34e-5")
    print("proton harness leaves ln kappa empty; family cap 24 paths")
    print("toy cbe 50 K and 40 K cold index, LI runtime")
    return 0


if __name__ == "__main__":
    sys.exit(main())

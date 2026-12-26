#!/usr/bin/env python3
"""Summarise the paired runs that bench.sbatch writes.

For each case the table gives the median wall time of each arm, the ratio of
the medians, the median of the paired ratios, how many pairs the second arm
won, and the two-sided sign test on that count. A case whose arms disagree on
the count of force or Hessian-product calls is marked: its arms did different
work, so its times do not compare the same calculation. The last column is the
difference of ln kappa that is largest in size.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import defaultdict


def sign_test(wins: int, pairs: int) -> float:
    """Return the two-sided p-value of `wins` out of `pairs` under a fair coin."""
    if pairs == 0:
        return math.nan
    tail = sum(math.comb(pairs, i) for i in range(min(wins, pairs - wins) + 1))
    return min(1.0, 2.0 * tail / 2**pairs)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: bench-summary.py RUNS.jsonl", file=sys.stderr)
        return 2
    cases: dict[tuple[str, float], dict[int, dict[str, dict]]] = defaultdict(dict)
    with open(sys.argv[1], encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                run = json.loads(line)
                key = (run["route"], float(run["temperature_K"]))
                cases[key].setdefault(run["pair"], {})[run["arm"]] = run
    if not cases:
        print("no runs", file=sys.stderr)
        return 1
    print(
        "case\tpairs\tmedian_A_s\tmedian_B_s\tA_over_B\tpaired_A_over_B"
        "\tB_wins\tsign_p\tsame_work\tln_kappa_B_minus_A"
    )
    status = 0
    for (route, temperature), pairs in sorted(cases.items()):
        whole = [pair for pair in pairs.values() if {"A", "B"} <= set(pair)]
        if len(whole) != len(pairs):
            status = 1
        if not whole:
            print(f"{route} {temperature:g}\t0\tno complete pair")
            continue
        a = [pair["A"]["wall_seconds"] for pair in whole]
        b = [pair["B"]["wall_seconds"] for pair in whole]
        ratios = [x / y for x, y in zip(a, b)]
        wins = sum(y < x for x, y in zip(a, b))
        ties = sum(y == x for x, y in zip(a, b))
        work = {
            (pair[arm]["forces"], pair[arm]["hvps"]) for pair in whole for arm in "AB"
        }
        shift = max(
            (pair["B"]["ln_kappa"] - pair["A"]["ln_kappa"] for pair in whole), key=abs
        )
        print(
            f"{route} {temperature:g}\t{len(whole)}"
            f"\t{statistics.median(a):.6f}\t{statistics.median(b):.6f}"
            f"\t{statistics.median(a) / statistics.median(b):.4f}"
            f"\t{statistics.median(ratios):.4f}"
            f"\t{wins}\t{sign_test(wins, len(whole) - ties):.4f}"
            f"\t{'yes' if len(work) == 1 else 'NO'}\t{shift:+.3e}"
        )
    return status


if __name__ == "__main__":
    sys.exit(main())

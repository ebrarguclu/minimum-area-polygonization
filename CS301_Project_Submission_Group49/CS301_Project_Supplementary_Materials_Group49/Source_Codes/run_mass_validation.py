"""
run_mass_validation.py - Section 7 (functional testing, random testing with
a validity oracle) and Section 3.2/5 (operation counts).

Part 1: 2000 random instances with random size n in [3, 400]; every output
        of the heuristic is checked by the oracle
          (a) it is a permutation of all input points,
          (b) it is a simple polygon (exact O(n^2) check),
          (c) area(output) <= area(convex hull).
Part 2: operation counts (candidates pushed / popped / validity checks)
        for growing n, to explain the measured running time.
Outputs: Experiment_Results/functional_testing/mass_validation.csv
         Experiment_Results/performance/operation_counts.csv
"""
import csv
import os

import numpy as np

from generator import generate_instance
from geometry import convex_hull, is_simple_polygon, twice_area
from heuristic import greedy_carving

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "Experiment_Results")


def part1(count=2000):
    rng = np.random.default_rng(301)
    out = os.path.join(BASE, "functional_testing", "mass_validation.csv")
    fails = stuck = 0
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "n", "seed", "is_permutation", "is_simple",
                    "area_le_hull", "stuck", "left_at_stuck", "flips"])
        for c in range(count):
            n = int(rng.integers(3, 401))
            seed = 8_000_000 + c
            P = generate_instance(n, seed=seed)
            order, st = greedy_carving(P, return_stats=True)
            perm = sorted(order) == list(range(n))
            simple = is_simple_polygon(P, order)
            le = twice_area(P, order) <= twice_area(P, convex_hull(P))
            fails += not (perm and simple and le)
            stuck += st["stuck"]
            w.writerow([c, n, seed, int(perm), int(simple), int(le),
                        int(st["stuck"]), st["left_at_stuck"], st["flips"]])
    print(f"part1: {count} instances, failures = {fails}, stuck (repair used) = {stuck}")


def part2():
    out = os.path.join(BASE, "performance", "operation_counts.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "instances", "hull_mean", "pushed_per_n",
                    "popped_per_n"])
        for n in [100, 200, 500, 1000, 2000, 4000]:
            reps = 5 if n <= 1000 else 2
            H, PU, PO = [], [], []
            for r in range(reps):
                P = generate_instance(n, seed=9_000_000 + 10 * n + r)
                _, st = greedy_carving(P, return_stats=True)
                H.append(st["hull_size"])
                PU.append(st["pushed"] / n)
                PO.append(st["popped"] / n)
            w.writerow([n, reps, np.mean(H), round(np.mean(PU), 2),
                        round(np.mean(PO), 2)])
            print(n, np.mean(H), np.mean(PU), np.mean(PO), flush=True)


if __name__ == "__main__":
    part1()
    part2()

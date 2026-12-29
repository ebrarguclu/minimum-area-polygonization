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


def part1(count=2000):  # ← 2000 RASTGELE ÖRNEK: her çıktı geçerli mi?
    rng = np.random.default_rng(301)  # ← n'yi rastgele seçmek için üreteç
    out = os.path.join(BASE, "functional_testing", "mass_validation.csv")
    fails = stuck = 0
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "n", "seed", "is_permutation", "is_simple",
                    "area_le_hull", "stuck", "left_at_stuck", "flips"])
        for c in range(count):
            n = int(rng.integers(3, 401))  # ← n rastgele, 3..400
            seed = 8_000_000 + c
            P = generate_instance(n, seed=seed)
            order, st = greedy_carving(P, return_stats=True)  # ← GMTC çalıştır
            perm = sorted(order) == list(range(n))  # ← ORACLE 1: her nokta bir kez mi?
            simple = is_simple_polygon(P, order)  # ← ORACLE 2: kesişme yok mu?
            le = twice_area(P, order) <= twice_area(P, convex_hull(P))  # ← ORACLE 3: alan ≤ hull alanı mı?
            fails += not (perm and simple and le)  # ← biri bile tutmazsa hata say (sonuç: 0)
            stuck += st["stuck"]  # ← repair kullanıldı mı? (sonuç: 267)
            w.writerow([c, n, seed, int(perm), int(simple), int(le),
                        int(st["stuck"]), st["left_at_stuck"], st["flips"]])
    print(f"part1: {count} instances, failures = {fails}, stuck (repair used) = {stuck}")


def part2():  # ← NOKTA BAŞINA PUSH/POP SAYISI (rapordaki Tablo 2)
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
                PU.append(st["pushed"] / n)  # ← heap'e eklenen / n
                PO.append(st["popped"] / n)  # ← heap'ten çıkarılan / n
            w.writerow([n, reps, np.mean(H), round(np.mean(PU), 2),
                        round(np.mean(PO), 2)])
            print(n, np.mean(H), np.mean(PU), np.mean(PO), flush=True)


if __name__ == "__main__":
    part1()
    part2()

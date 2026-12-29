"""
run_quality.py - Section 6: experimental analysis of solution quality.

Part A (small n, exact comparison): for n = 4..13 and INSTANCES random
instances per size we compute
    OPT  = brute-force minimum area,
    GMTC = area returned by the heuristic,
    STAR = area of the star-shaped baseline polygon,
and report the approximation ratio GMTC/OPT (mean, 90% CI, max) and the
percentage of instances solved optimally.  The brute-force running time is
also recorded (it illustrates the exponential growth).

Part B (large n, no optimum available): ratio of the polygon area to the
convex hull area, for GMTC and STAR, n = 20..2000.

Outputs: Experiment_Results/quality/*.csv, *.png
"""
import csv
import os
import time

import numpy as np
from scipy import stats

from baseline import star_polygon
from brute_force import brute_force_map
from generator import generate_instance
from geometry import convex_hull, is_simple_polygon, twice_area
from heuristic import greedy_carving

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "Experiment_Results", "quality")
SMALL_N = list(range(4, 14))  # ← küçük n: 4..13
INSTANCES = 50  # ← her küçük n için 50 örnek
LARGE_N = [20, 50, 100, 200, 500, 1000, 2000]  # ← büyük n: 20..2000
LARGE_INSTANCES = 20  # ← her büyük n için 20 örnek


def ci90(v):
    v = np.asarray(v, dtype=float)
    a = v.mean()
    if len(v) < 2 or v.std() == 0:
        return a, 0.0
    return a, stats.t.ppf(0.95, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def part_a():  # ← KÜÇÜK n: GMTC / OPT oranı
    raw = open(os.path.join(OUT, "quality_small_raw.csv"), "w", newline="")
    rw = csv.writer(raw)
    rw.writerow(["n", "seed", "opt_area", "gmtc_area", "star_area",
                 "ratio_gmtc", "ratio_star", "bf_seconds", "simple_polygons",
                 "gmtc_stuck"])
    summ = []
    for n in SMALL_N:
        rg, rs, tb, opt_hits, stuck = [], [], [], 0, 0
        for i in range(INSTANCES):
            seed = 5_000_000 + 100 * n + i  # ← tekrar üretilebilir seed
            P = generate_instance(n, seed=seed)
            t0 = time.perf_counter()
            o_opt, a_opt, st_bf = brute_force_map(P, return_stats=True)  # ← OPT (brute force) + süresi
            tb.append(time.perf_counter() - t0)
            o_h, st = greedy_carving(P, return_stats=True)  # ← GMTC
            o_s = star_polygon(P)  # ← STAR
            assert is_simple_polygon(P, o_h) and is_simple_polygon(P, o_s)  # ← ikisi de geçerli mi?
            a_h, a_s = twice_area(P, o_h), twice_area(P, o_s)
            assert a_h >= a_opt and a_s >= a_opt  # ← ikisi de ≥ OPT mi?
            rg.append(a_h / a_opt)  # ← oran = GMTC / OPT
            rs.append(a_s / a_opt)  # ← oran = STAR / OPT
            opt_hits += (a_h == a_opt)  # ← optimumu buldu mu?
            stuck += st["stuck"]
            rw.writerow([n, seed, a_opt / 2, a_h / 2, a_s / 2, a_h / a_opt,
                         a_s / a_opt, f"{tb[-1]:.5f}",
                         st_bf["simple_polygons"], int(st["stuck"])])
        mg, bg = ci90(rg)  # ← ortalama + %90 hata payı
        ms, bs = ci90(rs)
        mt, bt = ci90(tb)
        row = dict(n=n, instances=INSTANCES, ratio_mean=mg, ratio_ci_b=bg,
                   ratio_max=max(rg), optimal_pct=100 * opt_hits / INSTANCES,
                   star_ratio_mean=ms, star_ratio_ci_b=bs,
                   bf_time_mean=mt, bf_time_ci_b=bt, gmtc_stuck=stuck)
        summ.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()},
              flush=True)
    raw.close()
    with open(os.path.join(OUT, "quality_small_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)
    return summ


def part_b():  # ← BÜYÜK n: alan / hull alanı (OPT bilinmiyor)
    summ = []
    raw = open(os.path.join(OUT, "quality_large_raw.csv"), "w", newline="")
    rw = csv.writer(raw)
    rw.writerow(["n", "seed", "hull_area", "gmtc_area", "star_area",
                 "gmtc_over_hull", "star_over_hull", "gmtc_stuck"])
    for n in LARGE_N:
        gh, sh, stuck = [], [], 0
        for i in range(LARGE_INSTANCES):
            seed = 6_000_000 + 1000 * n + i
            P = generate_instance(n, seed=seed)
            hull = twice_area(P, convex_hull(P))  # ← hull alanı (en büyük olası alan)
            o_h, st = greedy_carving(P, return_stats=True)
            a_h = twice_area(P, o_h)
            a_s = twice_area(P, star_polygon(P))
            gh.append(a_h / hull)  # ← GMTC / hull
            sh.append(a_s / hull)  # ← STAR / hull
            stuck += st["stuck"]
            rw.writerow([n, seed, hull / 2, a_h / 2, a_s / 2, a_h / hull,
                         a_s / hull, int(st["stuck"])])
        mg, bg = ci90(gh)
        ms, bs = ci90(sh)
        row = dict(n=n, instances=LARGE_INSTANCES, gmtc_over_hull=mg,
                   gmtc_ci_b=bg, star_over_hull=ms, star_ci_b=bs,
                   gmtc_stuck=stuck)
        summ.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()},
              flush=True)
    raw.close()
    with open(os.path.join(OUT, "quality_large_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)
    return summ


def plots(sa, sb):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = [r["n"] for r in sa]
    plt.figure(figsize=(6.4, 4.2))
    plt.errorbar(n, [r["ratio_mean"] for r in sa], yerr=[r["ratio_ci_b"] for r in sa],
                 fmt="o-", capsize=4, color="#1f4e79", label="GMTC / OPT (mean, 90% CI)")
    plt.plot(n, [r["ratio_max"] for r in sa], "v:", color="#c0504d", label="GMTC / OPT (worst instance)")
    plt.axhline(1.0, color="k", lw=.8)
    plt.xlabel("number of points n")
    plt.ylabel("area ratio  heuristic / optimum")
    plt.title("Solution quality vs. exact brute force")
    plt.grid(alpha=.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "quality_ratio_small.png"), dpi=200)
    plt.close()

    fig, ax1 = plt.subplots(figsize=(6.4, 4.2))
    ax1.bar(n, [r["optimal_pct"] for r in sa], color="#9dc3e6")
    ax1.set_xlabel("number of points n")
    ax1.set_ylabel("instances solved optimally [%]")
    ax1.set_ylim(0, 105)
    ax1.set_title("How often GMTC finds the exact optimum")
    ax1.grid(alpha=.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "quality_optimal_pct.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(6.4, 4.2))
    plt.errorbar(n, [r["bf_time_mean"] for r in sa], yerr=[r["bf_time_ci_b"] for r in sa],
                 fmt="s-", capsize=3, color="#7030a0")
    plt.yscale("log")
    plt.xlabel("number of points n")
    plt.ylabel("brute-force time [s] (log)")
    plt.title("Brute force: exponential growth of running time")
    plt.grid(alpha=.3, which="both")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "bruteforce_time.png"), dpi=200)
    plt.close()

    nb = [r["n"] for r in sb]
    plt.figure(figsize=(6.4, 4.2))
    plt.errorbar(nb, [r["gmtc_over_hull"] for r in sb], yerr=[r["gmtc_ci_b"] for r in sb],
                 fmt="o-", capsize=4, color="#1f4e79", label="GMTC")
    plt.errorbar(nb, [r["star_over_hull"] for r in sb], yerr=[r["star_ci_b"] for r in sb],
                 fmt="s--", capsize=4, color="#7f7f7f", label="star-shaped baseline")
    plt.xscale("log")
    plt.ylim(0, 1)
    plt.xlabel("number of points n (log)")
    plt.ylabel("polygon area / convex hull area")
    plt.title("Area relative to the convex hull (large n)")
    plt.grid(alpha=.3, which="both")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "quality_vs_hull_large.png"), dpi=200)
    plt.close()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    sa = part_a()
    sb = part_b()
    plots(sa, sb)

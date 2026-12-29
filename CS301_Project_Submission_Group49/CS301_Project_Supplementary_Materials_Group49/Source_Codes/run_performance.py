"""
run_performance.py - Section 5: experimental analysis of the running time
of the GMTC heuristic.

For every input size n we time the heuristic on independent random
instances (one new instance per measurement) until the 90% confidence
interval [a-b, a+b] of the mean running time satisfies b/a < 0.1
(at least MIN_RUNS measurements, t-distribution).  Afterwards a straight
line is fitted to (log10 n, log10 mean time) by least squares.

Outputs (Experiment_Results/performance/):
    performance_raw.csv       every single measurement
    performance_summary.csv   n, runs, mean, std, CI, b/a, stuck count
    performance_fit.json      fitted lines
    perf_linear.png, perf_loglog.png
"""
import csv
import json
import os
import sys
import time

import numpy as np
from scipy import stats

from generator import generate_instance
from heuristic import greedy_carving

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "Experiment_Results", "performance")
SIZES = [10, 20, 50, 100, 200, 500, 1000, 2000, 3000, 4000]  # ← 10 farklı boyut
MIN_RUNS = {n: (30 if n <= 1000 else 20) for n in SIZES}  # ← en az 30 ölçüm (n > 1000 için 20)
MAX_RUNS = 200  # ← en fazla 200 ölçüm
CONF = 0.90  # ← %90 güven


def ci(values):  # ← GÜVEN ARALIĞI
    v = np.asarray(values, dtype=float)
    a = v.mean()  # ← a = ortalama
    s = v.std(ddof=1)  # ← s = standart sapma
    t = stats.t.ppf(1 - (1 - CONF) / 2, len(v) - 1)  # ← t = Student t tablosu değeri
    b = t * s / np.sqrt(len(v))  # ← b = hata payı = t·s/√m
    return a, s, b


def main(sizes):
    os.makedirs(OUT, exist_ok=True)
    raw = open(os.path.join(OUT, "performance_raw.csv"), "w", newline="")
    rw = csv.writer(raw)
    rw.writerow(["n", "run", "seed", "seconds", "hull_size", "carved",
                 "stuck", "left_at_stuck", "flips"])
    summary = []
    for n in sizes:  # ← her boyut için
        times = []
        stuck = 0
        run = 0
        while True:  # ← ölçüm döngüsü
            seed = 1_000_000 * 7 + n * 1000 + run  # ← her ölçümde yeni seed → YENİ nokta kümesi
            P = generate_instance(n, seed=seed)  # ← noktaları üret (süreye DAHİL DEĞİL)
            t0 = time.perf_counter()  # ← kronometre başla
            order, st = greedy_carving(P, return_stats=True)  # ← SADECE GMTC ölçülüyor
            dt = time.perf_counter() - t0  # ← kronometre dur
            times.append(dt)
            stuck += st["stuck"]
            rw.writerow([n, run, seed, f"{dt:.6f}", st["hull_size"],
                         st["carved"], int(st["stuck"]), st["left_at_stuck"],
                         st["flips"]])
            run += 1
            if run >= MIN_RUNS[n]:  # ← minimum ölçüm yapıldıysa
                a, s, b = ci(times)
                if b / a < 0.1 or run >= MAX_RUNS:  # ← KURAL: b/a < 0.1 (hata payı < %10) → dur
                    break
        raw.flush()
        a, s, b = ci(times)
        row = dict(n=n, runs=run, mean_s=a, std_s=s, ci_low=a - b,
                   ci_high=a + b, b=b, b_over_a=b / a, stuck_runs=stuck)
        summary.append(row)
        print(f"n={n:5d} runs={run:3d} mean={a:.5f}s  CI90=[{a-b:.5f},{a+b:.5f}]"
              f"  b/a={b/a:.4f}  stuck={stuck}", flush=True)
    raw.close()

    with open(os.path.join(OUT, "performance_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    make_fit_and_plots(summary)


def fit(ns, ts):  # ← LOG-LOG DOĞRU UYDURMA
    x, y = np.log10(ns), np.log10(ts)  # ← log10 n ve log10 süre
    slope, intercept, r, _, se = stats.linregress(x, y)  # ← en küçük kareler: eğim = üs, r² = uyum
    return dict(slope=slope, intercept=intercept, r2=r * r, slope_se=se,
                n_min=int(min(ns)), n_max=int(max(ns)))


def make_fit_and_plots(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns = np.array([r["n"] for r in summary], dtype=float)
    ts = np.array([r["mean_s"] for r in summary])
    lo = np.array([r["ci_low"] for r in summary])
    hi = np.array([r["ci_high"] for r in summary])
    fits = {"all_sizes": fit(ns, ts)}  # ← tüm boyutlarla (eğim 1.74)
    big = ns >= 200
    fits["n_ge_200"] = fit(ns[big], ts[big])  # ← n ≥ 200 ile (ASIL SONUÇ: eğim 1.90, R² 0.999)
    with open(os.path.join(OUT, "performance_fit.json"), "w") as f:
        json.dump(fits, f, indent=2)

    fa, fb = fits["all_sizes"], fits["n_ge_200"]
    xx = np.logspace(np.log10(ns.min()), np.log10(ns.max()), 100)

    plt.figure(figsize=(6.4, 4.2))
    plt.errorbar(ns, ts, yerr=[ts - lo, hi - ts], fmt="o", color="#1f4e79",
                 capsize=4, label="mean running time (90% CI)")
    plt.plot(xx, 10 ** fb["intercept"] * xx ** fb["slope"], "--", color="#c0504d",
             label=f"fit (n ≥ 200): T = {10**fb['intercept']:.2e}·n^{fb['slope']:.2f}")
    plt.xlabel("number of points n")
    plt.ylabel("running time [s]")
    plt.title("GMTC heuristic - running time")
    plt.grid(alpha=.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "perf_linear.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(6.4, 4.2))
    plt.errorbar(ns, ts, yerr=[ts - lo, hi - ts], fmt="o", color="#1f4e79",
                 capsize=4, label="mean running time (90% CI)")
    plt.plot(xx, 10 ** fa["intercept"] * xx ** fa["slope"], ":", color="#7f7f7f",
             label=f"fit (all n): slope {fa['slope']:.2f}, R²={fa['r2']:.3f}")
    xb = xx[xx >= 200]
    plt.plot(xb, 10 ** fb["intercept"] * xb ** fb["slope"], "--", color="#c0504d",
             label=f"fit (n ≥ 200): slope {fb['slope']:.2f}, R²={fb['r2']:.3f}")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("number of points n (log)")
    plt.ylabel("running time [s] (log)")
    plt.title("GMTC heuristic - log-log plot")
    plt.grid(alpha=.3, which="both")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "perf_loglog.png"), dpi=200)
    plt.close()
    print(json.dumps(fits, indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--plots-only":
        import pandas as pd
        df = pd.read_csv(os.path.join(OUT, "performance_summary.csv"))
        make_fit_and_plots(df.to_dict("records"))
    else:
        main(SIZES)

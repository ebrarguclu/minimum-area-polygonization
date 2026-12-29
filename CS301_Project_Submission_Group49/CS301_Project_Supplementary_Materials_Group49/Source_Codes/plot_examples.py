"""
plot_examples.py - figures used in Sections 1.4, 2.2 and 8 of the report.

    fig_examples.png       different aspects of the problem on one instance
    fig_carving_steps.png  the GMTC heuristic step by step
    fig_stuck.png          a real instance on which carving gets stuck
    fig_large.png          GMTC result for n = 300
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baseline import star_polygon
from brute_force import brute_force_map
from generator import generate_instance
from geometry import convex_hull, twice_area
from heuristic import greedy_carving

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "Experiment_Results", "figures")
BLUE, RED, GREY = "#1f4e79", "#c0504d", "#7f7f7f"


def draw(ax, P, order=None, title="", color=BLUE, fill=True, closed=True,
         highlight=None, labels=False):
    if order is not None:
        Q = P[list(order) + ([order[0]] if closed else [])]
        if fill and closed:
            ax.fill(Q[:, 0], Q[:, 1], color=color, alpha=.18, lw=0)
        ax.plot(Q[:, 0], Q[:, 1], "-", color=color, lw=1.6)
    ax.plot(P[:, 0], P[:, 1], "o", color="k", ms=4, zorder=3)
    if highlight is not None and len(highlight):
        H = P[list(highlight)]
        ax.plot(H[:, 0], H[:, 1], "o", color=RED, ms=7, zorder=4)
        ax.plot(H[:, 0], H[:, 1], "o", mfc="none", mec=RED, mew=2, ms=16, zorder=4)
    if labels:
        for i, (x, y) in enumerate(P):
            ax.annotate(str(i), (x, y), textcoords="offset points",
                        xytext=(4, 4), fontsize=7)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def find_instance(n, coord_max, want_suboptimal=True, start=0):
    for seed in range(start, start + 5000):
        P = generate_instance(n, coord_max=coord_max, seed=seed)
        if len(convex_hull(P)) > n - 4:
            continue
        o_opt, a_opt = brute_force_map(P)
        o_h = greedy_carving(P)
        if (twice_area(P, o_h) > a_opt) == want_suboptimal:
            return seed, P, o_opt, a_opt, o_h


def fig_examples():
    seed, P, o_opt, a_opt, o_h = find_instance(10, 100)
    hull = convex_hull(P)
    star = star_polygon(P)
    a_h = twice_area(P, o_h)
    rng = np.random.default_rng(3)
    cross = list(rng.permutation(len(P)))
    fig, axs = plt.subplots(2, 3, figsize=(10, 6.6))
    draw(axs[0, 0], P, hull, f"(a) point set S (n=10) and CH(S)\narea(CH) = {twice_area(P, hull)/2:g}",
         color=GREY, fill=False)
    draw(axs[0, 1], P, cross, "(b) INVALID: Hamiltonian cycle\nwith crossing edges", color=RED, fill=False)
    draw(axs[0, 2], P, star, f"(c) valid (star-shaped) polygonization\narea = {twice_area(P, star)/2:g}",
         color=GREY)
    draw(axs[1, 0], P, o_opt, f"(d) OPTIMAL (brute force)\narea = {a_opt/2:g}", color=BLUE)
    draw(axs[1, 1], P, o_h, f"(e) GMTC heuristic\narea = {a_h/2:g}  (ratio {a_h/a_opt:.3f})",
         color=RED)
    k = 9
    C = np.array([(int(50 + 40 * np.cos(2 * np.pi * i / k + .3)),
                   int(50 + 40 * np.sin(2 * np.pi * i / k + .3))) for i in range(k)])
    draw(axs[1, 2], C, convex_hull(C),
         "(f) convex position: the hull is the\nONLY polygonization (trivial case)", color=BLUE)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_examples.png"), dpi=200)
    plt.close()
    return seed, P, o_opt, a_opt, o_h


def fig_steps(P):
    trace = []
    order = greedy_carving(P, trace=trace)
    hull = convex_hull(P)
    # rebuild intermediate polygons
    polys = [list(hull)]
    cur = list(hull)
    for (a, q, b) in trace:
        i = cur.index(a)
        cur = cur[:i + 1] + [q] + cur[i + 1:]
        polys.append(list(cur))
    k = len(polys)
    cols = min(k, 4)
    rows = (k + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.6 * rows))
    axs = np.atleast_1d(axs).ravel()
    for t, poly in enumerate(polys):
        rem = [i for i in range(len(P)) if i not in poly]
        if t == 0:
            title = f"start: convex hull\narea = {twice_area(P, poly)/2:g}"
        else:
            a, q, b = trace[t - 1]
            title = f"step {t}: insert {q} into ({a},{b})\narea = {twice_area(P, poly)/2:g}"
        draw(axs[t], P, poly, title, highlight=rem, labels=True)
        if t > 0:
            a, q, b = trace[t - 1]
            T = P[[a, q, b, a]]
            axs[t].fill(T[:, 0], T[:, 1], color=RED, alpha=.35, lw=0)
    for ax in axs[k:]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_carving_steps.png"), dpi=200)
    plt.close()
    return order


def fig_stuck():
    for seed in range(1000, 1100):
        P = generate_instance(100, seed=seed)
        trace = []
        order, st = greedy_carving(P, return_stats=True, trace=trace)
        if st["stuck"]:
            break
    cur = list(convex_hull(P))
    for (a, q, b) in trace:
        i = cur.index(a)
        cur = cur[:i + 1] + [q] + cur[i + 1:]
    rem = [i for i in range(len(P)) if i not in cur]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8))
    draw(axs[0], P, cur, f"(a) n=100 (seed {seed}): carving is stuck,\n"
         f"{len(rem)} point(s) left (red), no valid move", color=BLUE, highlight=rem)
    draw(axs[1], P, order, f"(b) after nearest-edge insertion + 2-opt untangling\n"
         f"({st['flips']} untangling move(s)) - valid simple polygon", color=RED)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_stuck.png"), dpi=200)
    plt.close()
    return seed, st


def fig_large():
    P = generate_instance(300, seed=2027)
    o = greedy_carving(P)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    r = twice_area(P, o) / twice_area(P, convex_hull(P))
    draw(ax, P, o, f"GMTC on n=300 random points\narea = {r:.3f} x area(CH)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_large.png"), dpi=200)
    plt.close()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    seed, P, o_opt, a_opt, o_h = fig_examples()
    print("example seed", seed, "opt", a_opt / 2, "gmtc", twice_area(P, o_h) / 2)
    np.savetxt(os.path.join(OUT, "example_instance_n10.txt"), P, fmt="%d")
    fig_steps(P)
    print("stuck example", fig_stuck())
    fig_large()

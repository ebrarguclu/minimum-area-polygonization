"""
brute_force.py - exact algorithm for Minimum Area Polygonization.

Exhaustive search with backtracking:
    * vertex 0 is fixed as the start of the polygon (every cyclic order
      can be rotated so that it starts at vertex 0);
    * the boundary is built as a path, one vertex at a time; a branch is
      abandoned as soon as the newest edge crosses an earlier edge
      (such a partial path can never be completed to a simple polygon);
    * when all n vertices are used the closing edge is checked, the area
      is computed with the shoelace formula, and the best polygon is kept;
    * each polygon is met twice (once per orientation); we only evaluate
      it when path[1] < path[n-1], which keeps exactly one of the two.

Every simple polygonization is enumerated exactly once, so the returned
polygon is optimal.  Worst-case running time O(n!), memory O(n^4) for the
crossing table (n <= 13 in practice) + O(n) recursion stack.
"""
import sys
import time

from geometry import segments_cross, twice_area


def build_cross_table(pts):
    """cross[e][f] for edge ids e = i*n + j.  O(n^4) time/space."""
    n = len(pts)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j]
    table = {}
    for (i, j) in edges:
        row = set()
        for (k, l) in edges:
            if len({i, j, k, l}) == 4 and segments_cross(pts[i], pts[j], pts[k], pts[l]):
                row.add(k * n + l)
                row.add(l * n + k)
        table[i * n + j] = row
    return table


def brute_force_map(points, return_stats=False):
    pts = [(int(x), int(y)) for x, y in points]
    n = len(pts)
    if n < 3:
        raise ValueError("need at least 3 points")
    cross = build_cross_table(pts)

    best = [None, None]          # [twice_area, order]
    path = [0]
    used = [False] * n
    used[0] = True
    edges = []                   # edge ids of the current path, in order
    stats = {"nodes": 0, "leaves": 0, "simple_polygons": 0}

    def dfs(last):
        stats["nodes"] += 1
        if len(path) == n:
            stats["leaves"] += 1
            if path[1] > path[-1]:          # orientation symmetry breaking
                return
            close = last * n + 0
            bad = cross[close]
            # closing edge must not cross any path edge except the first
            # and the last one (they share an endpoint with it)
            for f in edges[1:-1]:
                if f in bad:
                    return
            stats["simple_polygons"] += 1
            a2 = twice_area(pts, path)
            if best[0] is None or a2 < best[0]:
                best[0] = a2
                best[1] = list(path)
            return
        for v in range(1, n):
            if used[v]:
                continue
            e = last * n + v
            bad = cross[e]
            ok = True
            for f in edges[:-1]:            # last path edge shares 'last'
                if f in bad:
                    ok = False
                    break
            if not ok:
                continue
            used[v] = True
            path.append(v)
            edges.append(e)
            dfs(v)
            edges.pop()
            path.pop()
            used[v] = False

    dfs(0)
    order, a2 = best[1], best[0]
    if return_stats:
        return order, a2, stats
    return order, a2


if __name__ == "__main__":
    from generator import generate_instance
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    P = generate_instance(n, seed=1)
    t = time.perf_counter()
    order, a2, st = brute_force_map(P, return_stats=True)
    print("n =", n, "order =", order, "area =", a2 / 2, st,
          "time = %.3fs" % (time.perf_counter() - t))

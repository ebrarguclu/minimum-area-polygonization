"""
heuristic.py - Greedy Max-Triangle Carving (GMTC) heuristic for
Minimum Area Polygonization.

Idea
----
Start with the convex hull CH(S) (a simple polygon that contains every
other point in its interior).  Repeatedly "carve" a triangle out of the
current polygon P: pick a boundary edge (a, b) and a not-yet-used interior
point q, and replace the edge a->b by the two edges a->q->b.  This removes
the triangle abq from P.  The move is VALID when
    (i)   q lies to the left of a->b            (P is kept counter-clockwise),
    (ii)  the segments aq and qb cross no edge of P,
    (iii) no other unused point lies inside triangle abq.
Greedy rule: among all valid moves choose the one that removes the LARGEST
triangle.  Stop when all points are on the boundary.

Efficient bookkeeping
---------------------
* For a fixed edge (a, b), condition (iii) holds for q exactly when q is
  minimal in the 2-D dominance order of (angle at a, angle at b); these
  "staircase" points are found with one sort + one prefix minimum.
  Candidates (area, a, b, q) are pushed into a max-heap when the edge is
  created.
* Validity of a move can only be LOST over time, never gained (the
  polygon only shrinks), so stale candidates are simply discarded when they
  are popped (lazy deletion).  The first candidate that is valid when
  popped is therefore the maximum-area valid move.
* If the heap becomes empty while points remain (no valid carving move
  exists - this can happen, see the report), a repair phase runs:
  Phase 2 inserts every remaining point into its nearest edge, and
  Phase 3 removes all crossings by 2-opt "untangling" moves
  (van Leeuwen & Schoone, 1981).  Hence the output is ALWAYS a simple
  polygon through all input points.

Worst-case time: O(n^3) for the carving phase, O(n^4) for the repair
phase; memory O(n^2).  See the report, Section 3.2.
"""
import heapq

import numpy as np

from geometry import convex_hull


def greedy_carving(points, return_stats=False, max_carvings=None, trace=None):
    """Return the vertex order (list of point indices, counter-clockwise for
    the carving phase) of a simple polygon through all points.
    return_stats : also return a dict of counters
    max_carvings : stop carving early (testing the repair phase only)
    trace        : optional list; receives (a, q, b) for every carving step
    """
    P = np.asarray(points, dtype=np.int64)
    n = len(P)
    if n < 3:
        raise ValueError("need at least 3 points")
    X = P[:, 0]
    Y = P[:, 1]

    hull = convex_hull(P)
    h = len(hull)
    nxt = np.full(n, -1, dtype=np.int64)
    on_poly = np.zeros(n, dtype=bool)
    for i in range(h):
        nxt[hull[i]] = hull[(i + 1) % h]
        on_poly[hull[i]] = True
    prv = np.full(n, -1, dtype=np.int64)
    prv[nxt[hull]] = hull
    remaining = ~on_poly

    heap = []
    stats = {"hull_size": h, "pushed": 0, "popped": 0, "rejected": 0,
             "carved": 0, "stuck": False, "left_at_stuck": 0, "flips": 0}

    def push_candidates(a, b):
        """All q that form an EMPTY triangle with edge a->b (left side)."""
        R = np.flatnonzero(remaining)
        if R.size == 0:
            return
        ax, ay, bx, by = X[a], Y[a], X[b], Y[b]
        rx, ry = X[R], Y[R]
        cr = (bx - ax) * (ry - ay) - (by - ay) * (rx - ax)   # 2*area, exact
        m = cr > 0
        if not m.any():
            return
        L, crL, rx, ry = R[m], cr[m], rx[m], ry[m]
        th_a = np.arctan2(crL, (bx - ax) * (rx - ax) + (by - ay) * (ry - ay))
        th_b = np.arctan2(crL, (ax - bx) * (rx - bx) + (ay - by) * (ry - by))
        order = np.argsort(th_a, kind="stable")
        tb = th_b[order]
        run_min = np.minimum.accumulate(tb)
        is_min = np.empty(tb.size, dtype=bool)
        is_min[0] = True
        is_min[1:] = tb[1:] < run_min[:-1]
        for k in order[is_min]:
            heapq.heappush(heap, (-int(crL[k]), int(a), int(b), int(L[k])))
        stats["pushed"] += int(is_min.sum())

    cache = {"version": -1}
    version = [0]                             # bumped after every carving

    def boundary_edges():
        """Coordinates of all current polygon edges (cached per version)."""
        if cache["version"] != version[0]:
            U = np.flatnonzero(on_poly)
            V = nxt[U]
            cache.update(version=version[0], U=U, V=V,
                         ux=X[U], uy=Y[U], vx=X[V], vy=Y[V])
        return cache

    def crosses_boundary(q, v):
        """Does the segment (q, v) cross an edge not incident to vertex v?
        (q is an unused interior point, v a polygon vertex.)"""
        c = boundary_edges()
        qx, qy, px, py = X[q], Y[q], X[v], Y[v]
        ux, uy, wx, wy = c["ux"], c["uy"], c["vx"], c["vy"]
        d1 = np.sign((px - qx) * (uy - qy) - (py - qy) * (ux - qx))
        d2 = np.sign((px - qx) * (wy - qy) - (py - qy) * (wx - qx))
        d3 = np.sign((wx - ux) * (qy - uy) - (wy - uy) * (qx - ux))
        d4 = np.sign((wx - ux) * (py - uy) - (wy - uy) * (px - ux))
        hit = (d1 * d2 < 0) & (d3 * d4 < 0)
        # edges incident to v never cross (q,v) properly: their orientation
        # value d3/d4 at v is 0, so they are excluded automatically.
        return bool(hit.any())

    def is_valid(a, b, q):
        if not remaining[q] or nxt[a] != b:
            return False                      # edge or point already gone
        # (ii) new edges a-q and q-b must not cross the boundary
        if crosses_boundary(q, a) or crosses_boundary(q, b):
            return False
        # (iii) emptiness of triangle abq w.r.t. other unused points
        R = np.flatnonzero(remaining)
        R = R[R != q]
        if R.size:
            rx, ry = X[R], Y[R]
            inside = ((X[b] - X[a]) * (ry - Y[a]) - (Y[b] - Y[a]) * (rx - X[a]) > 0) & \
                     ((X[q] - X[b]) * (ry - Y[b]) - (Y[q] - Y[b]) * (rx - X[b]) > 0) & \
                     ((X[a] - X[q]) * (ry - Y[q]) - (Y[a] - Y[q]) * (rx - X[q]) > 0)
            if inside.any():
                return False
        return True

    for i in range(h):
        push_candidates(hull[i], hull[(i + 1) % h])

    left = int(remaining.sum())
    while left > 0:
        if not heap:
            break                             # no valid move exists: stuck
        if max_carvings is not None and stats["carved"] >= max_carvings:
            break                             # (used only by the unit tests)
        neg_area, a, b, q = heapq.heappop(heap)
        stats["popped"] += 1
        if not is_valid(a, b, q):
            stats["rejected"] += 1
            continue
        # carve triangle abq: a -> q -> b
        nxt[a] = q; prv[q] = a
        nxt[q] = b; prv[b] = q
        on_poly[q] = True
        remaining[q] = False
        version[0] += 1
        left -= 1
        stats["carved"] += 1
        if trace is not None:
            trace.append((int(a), int(q), int(b)))
        push_candidates(a, q)
        push_candidates(q, b)

    order = [int(hull[0])]
    v = int(nxt[hull[0]])
    while v != hull[0]:
        order.append(v)
        v = int(nxt[v])

    if left > 0:
        # ---- Phase 2 + 3 (only when stuck): insert & untangle -----------
        stats["stuck"] = True
        stats["left_at_stuck"] = left
        rest = [int(i) for i in np.flatnonzero(remaining)]
        order, new_edges = insert_nearest_edge(P, order, rest)
        order, stats["flips"] = untangle(P, order, new_edges)

    if return_stats:
        return order, stats
    return order


# ----------------------------------------------------------------------
# Repair phase (used only when no valid carving move exists)
# ----------------------------------------------------------------------
def insert_nearest_edge(P, order, rest):
    """Phase 2: insert every remaining point q into the cycle edge that is
    closest to q (classic insertion heuristic).  The cycle may now cross
    itself, but every crossing involves one of the returned new edges."""
    X = P[:, 0].astype(np.float64)
    Y = P[:, 1].astype(np.float64)
    cyc = list(order)
    new_edges = []
    for q in rest:
        A = np.array(cyc)
        B = np.roll(A, -1)
        ax, ay, bx, by = X[A], Y[A], X[B], Y[B]
        dx, dy = bx - ax, by - ay
        t = ((X[q] - ax) * dx + (Y[q] - ay) * dy) / (dx * dx + dy * dy)
        t = np.clip(t, 0.0, 1.0)
        d2 = (ax + t * dx - X[q]) ** 2 + (ay + t * dy - Y[q]) ** 2
        k = int(np.argmin(d2))
        a, b = cyc[k], cyc[(k + 1) % len(cyc)]
        cyc.insert(k + 1, q)
        new_edges += [(a, q), (q, b)]
    return cyc, new_edges


def untangle(P, order, suspects):
    """Phase 3: 2-opt untangling (van Leeuwen & Schoone 1981).
    While some suspect edge crosses another edge, replace the two crossing
    edges (c_i,c_i+1), (c_j,c_j+1) by (c_i,c_j), (c_i+1,c_j+1), i.e. reverse
    c_i+1..c_j.  Each move strictly shortens the perimeter, so the loop
    terminates (at most O(n^3) moves) with a simple polygon.
    Invariant: every crossing pair contains an edge of `suspects`."""
    X, Y = P[:, 0], P[:, 1]
    cyc = np.array(order, dtype=np.int64)
    m = len(cyc)
    pos = np.empty(len(P), dtype=np.int64)
    pos[cyc] = np.arange(m)
    stack = list(suspects)
    flips = 0
    while stack:
        u, v = stack.pop()
        i, j = int(pos[u]), int(pos[v])
        if (i + 1) % m == j:
            pass
        elif (j + 1) % m == i:
            i, j = j, i
        else:
            continue                          # edge no longer in the cycle
        A = cyc
        B = np.roll(cyc, -1)
        keep = (A != u) & (A != v) & (B != u) & (B != v)
        ux, uy, vx, vy = X[u], Y[u], X[v], Y[v]
        cx, cy, dx_, dy_ = X[A], Y[A], X[B], Y[B]
        d1 = np.sign((vx - ux) * (cy - uy) - (vy - uy) * (cx - ux))
        d2 = np.sign((vx - ux) * (dy_ - uy) - (vy - uy) * (dx_ - ux))
        d3 = np.sign((dx_ - cx) * (uy - cy) - (dy_ - cy) * (ux - cx))
        d4 = np.sign((dx_ - cx) * (vy - cy) - (dy_ - cy) * (vx - cx))
        hit = np.flatnonzero(keep & (d1 * d2 < 0) & (d3 * d4 < 0))
        if hit.size == 0:
            continue
        k = int(hit[0])
        s, t = sorted((i, k))                 # edges start at positions s < t
        seg = cyc[s + 1:t + 1][::-1].copy()   # reverse c_{s+1} .. c_t
        cyc[s + 1:t + 1] = seg
        pos[seg] = np.arange(s + 1, t + 1)
        flips += 1
        stack.append((int(cyc[s]), int(cyc[s + 1])))
        stack.append((int(cyc[t]), int(cyc[(t + 1) % m])))
    return [int(c) for c in cyc], flips

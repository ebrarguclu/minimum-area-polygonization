"""
geometry.py - exact geometric primitives used by every other module.

All input points have integer coordinates (|x|, |y| <= 10**6), so every
orientation determinant is an exact integer that fits in int64 / float64
without rounding.  This makes all predicates below exact (no epsilon).

General position assumption (guaranteed by generator.py):
    * all points are distinct
    * no three points are collinear
Under this assumption two segments with four distinct endpoints intersect
if and only if they cross properly.
"""
import numpy as np


def orient(a, b, c):
    """Twice the signed area of triangle abc (>0: counter-clockwise turn)."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_cross(p1, p2, q1, q2):
    """True iff the closed segments p1p2 and q1q2 cross properly.
    (Segments that share an endpoint are never reported as crossing;
    under general position this is the only way they can touch.)"""
    d1 = orient(p1, p2, q1)
    d2 = orient(p1, p2, q2)
    d3 = orient(q1, q2, p1)
    d4 = orient(q1, q2, p2)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and \
        d1 != 0 and d2 != 0 and d3 != 0 and d4 != 0


def twice_area(points, order):
    """Twice the (absolute) area of the polygon visiting `order` (shoelace).
    Returned as an exact Python int."""
    s = 0
    m = len(order)
    for i in range(m):
        x1, y1 = points[order[i]]
        x2, y2 = points[order[(i + 1) % m]]
        s += int(x1) * int(y2) - int(x2) * int(y1)
    return abs(s)


def convex_hull(points):
    """Andrew's monotone chain.  Returns hull vertex indices in CCW order.
    O(n log n)."""
    pts = np.asarray(points)
    idx = sorted(range(len(pts)), key=lambda i: (int(pts[i][0]), int(pts[i][1])))
    if len(idx) <= 2:
        return idx

    def build(seq):
        h = []
        for i in seq:
            while len(h) >= 2 and orient(pts[h[-2]], pts[h[-1]], pts[i]) <= 0:
                h.pop()
            h.append(i)
        return h

    lower = build(idx)
    upper = build(reversed(idx))
    return lower[:-1] + upper[:-1]


def is_simple_polygon(points, order):
    """Exact O(m^2) check (vectorised with numpy) that the closed polygonal
    chain `order` is a simple polygon: at least 3 vertices, no repeated
    vertex, and no two non-adjacent edges intersect."""
    m = len(order)
    if m < 3 or len(set(order)) != m:
        return False
    P = np.asarray(points, dtype=np.int64)[list(order)]
    A = P
    B = np.roll(P, -1, axis=0)          # edge i = (A[i], B[i])
    for i in range(m):
        a, b = A[i], B[i]
        # candidate edges j that are not adjacent to i (and j > i)
        j = np.arange(i + 2, m)
        if i == 0:
            j = j[j != m - 1]           # edge m-1 is adjacent to edge 0
        if j.size == 0:
            continue
        C, D = A[j], B[j]
        d1 = np.sign((b[0] - a[0]) * (C[:, 1] - a[1]) - (b[1] - a[1]) * (C[:, 0] - a[0]))
        d2 = np.sign((b[0] - a[0]) * (D[:, 1] - a[1]) - (b[1] - a[1]) * (D[:, 0] - a[0]))
        d3 = np.sign((D[:, 0] - C[:, 0]) * (a[1] - C[:, 1]) - (D[:, 1] - C[:, 1]) * (a[0] - C[:, 0]))
        d4 = np.sign((D[:, 0] - C[:, 0]) * (b[1] - C[:, 1]) - (D[:, 1] - C[:, 1]) * (b[0] - C[:, 0]))
        if np.any((d1 * d2 <= 0) & (d3 * d4 <= 0)):
            return False
    return True


def in_general_position(points):
    """True iff all points are distinct and no three are collinear.
    O(n^2 log n) using reduced direction vectors per anchor point."""
    P = np.asarray(points, dtype=np.int64)
    n = len(P)
    if len({(int(x), int(y)) for x, y in P}) != n:
        return False
    return len(collinear_offenders(P)) == 0


def collinear_offenders(P):
    """Return a set of indices k such that k is the largest index of some
    collinear triple.  Empty set <=> no three points collinear."""
    P = np.asarray(P, dtype=np.int64)
    n = len(P)
    bad = set()
    for i in range(n - 2):
        d = P[i + 1:] - P[i]
        g = np.gcd(d[:, 0], d[:, 1])
        g[g == 0] = 1
        d = d // g[:, None]
        # canonical sign: first non-zero component positive
        neg = (d[:, 0] < 0) | ((d[:, 0] == 0) & (d[:, 1] < 0))
        d[neg] *= -1
        key = d[:, 0] * 4_000_003 + d[:, 1]
        order = np.argsort(key, kind="stable")
        ks = key[order]
        dup = np.flatnonzero(ks[1:] == ks[:-1])
        for t in dup:
            j1 = i + 1 + order[t]
            j2 = i + 1 + order[t + 1]
            bad.add(int(max(j1, j2)))
    return bad

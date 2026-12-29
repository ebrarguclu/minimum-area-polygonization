"""
baseline.py - a simple reference polygonization used only for comparison
in the quality experiments (Section 6).

star_polygon: sort all points by polar angle around the lowest point.
The result is always a simple (star-shaped) polygon, O(n log n), but it
makes no attempt to minimise the area.
"""
import math

import numpy as np


def star_polygon(points):  # ← STAR (baseline): alanı hiç umursamayan basit yöntem, sadece kıyas için
    P = np.asarray(points, dtype=np.int64)
    n = len(P)
    p0 = min(range(n), key=lambda i: (int(P[i][1]), int(P[i][0])))  # ← en alttaki nokta p0
    others = [i for i in range(n) if i != p0]
    others.sort(key=lambda i: math.atan2(int(P[i][1] - P[p0][1]),  # ← diğerlerini p0'a göre AÇIYA göre sırala
                                         int(P[i][0] - P[p0][0])))
    return [p0] + others  # ← p0 + açı sırası = her zaman geçerli çokgen

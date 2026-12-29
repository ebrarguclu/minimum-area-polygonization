"""
generator.py - parametric random instance generator for
Minimum Area Polygonization (MAP).

generate_instance(n, coord_max=10**6, seed=None)
    returns an (n x 2) int64 numpy array of n points that are
      * uniformly distributed on the integer grid [0, coord_max]^2,
      * pairwise distinct,
      * in general position (no three collinear).

Algorithm (rejection sampling):
    1. draw n points uniformly at random from the grid;
    2. replace duplicated points by fresh random points;
    3. find every point that is the highest-index member of a collinear
       triple and replace it by a fresh random point;
    4. repeat 2-3 until no duplicate and no collinear triple remains.
With coord_max = 10^6 the expected number of collinear triples is far
below 1 for the sizes used in the experiments, so in practice the loop
almost always finishes after the first verification round.
Cost: O(n^2 log n) per verification round (see geometry.collinear_offenders).

Command line:  python generator.py N [SEED]   -> prints the points.
"""
import sys
import numpy as np

from geometry import collinear_offenders


def generate_instance(n, coord_max=10**6, seed=None):  # ← RASTGELE ÖRNEK ÜRETİCİ (deneylerdeki bütün noktalar buradan)
    if n < 3:  # ← en az 3 nokta
        raise ValueError("MAP needs at least 3 points")
    if coord_max < 2 * n:
        raise ValueError("grid too small for n points in general position")
    rng = np.random.default_rng(seed)  # ← seed'li rastgele sayı üreteci: aynı seed → aynı noktalar
    P = rng.integers(0, coord_max + 1, size=(n, 2), dtype=np.int64)  # ← n noktayı UNIFORM rastgele çek, [0, 10⁶] × [0, 10⁶]
    while True:  # ← sorun kalmayana kadar tekrarla
        # step 2: duplicates
        seen = {}
        dups = []
        for i, (x, y) in enumerate(P):  # ← aynı yere düşen noktaları bul
            key = (int(x), int(y))
            if key in seen:
                dups.append(i)
            else:
                seen[key] = i
        if dups:
            P[dups] = rng.integers(0, coord_max + 1, size=(len(dups), 2), dtype=np.int64)  # ← aynı yere düşenleri YENİDEN ÇEK
            continue
        # step 3: collinear triples
        bad = sorted(collinear_offenders(P))  # ← aynı doğruya düşen üçlüleri bul
        if not bad:  # ← sorun yoksa
            return P  # ← bitti, noktaları döndür
        P[bad] = rng.integers(0, coord_max + 1, size=(len(bad), 2), dtype=np.int64)  # ← sorunlu noktaları YENİDEN ÇEK


def save_instance(P, path):
    np.savetxt(path, P, fmt="%d", header=f"{len(P)} points (x y)")


def load_instance(path):
    return np.loadtxt(path, dtype=np.int64, ndmin=2)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else None
    for x, y in generate_instance(n, seed=seed):
        print(x, y)

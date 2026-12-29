"""
test_heuristic.py - functional testing of the GMTC heuristic (Section 7).

Run:   python -m pytest -v test_heuristic.py
or:    python -m coverage run --branch -m pytest test_heuristic.py
       python -m coverage report -m

Test design (techniques from the lectures):
  * black-box: equivalence partitioning + boundary value analysis
  * oracle-based random testing (validity oracle + brute-force oracle)
  * metamorphic testing (translation / rotation / scaling / reordering)
  * white-box: tests written to execute every branch of heuristic.py,
    measured with coverage.py (statement + branch coverage)
"""
import itertools
import unittest

import numpy as np

from brute_force import brute_force_map
from generator import generate_instance
from geometry import (convex_hull, in_general_position, is_simple_polygon,
                      twice_area)
from heuristic import greedy_carving, insert_nearest_edge, untangle


def check_valid(tc, P, order):  # ← ORACLE: çıktı doğru mu? (optimumu bilmeden)
    """Validity oracle: permutation of all points + simple polygon."""
    tc.assertEqual(sorted(order), list(range(len(P))))  # ← her nokta tam bir kez mi?
    tc.assertTrue(is_simple_polygon(P, order))  # ← kesişme yok mu?


def exhaustive_min_area(P):  # ← BAĞIMSIZ ORACLE: bütün permütasyonları dene (n ≤ 7)
    """Independent oracle: try every permutation (n <= 7)."""
    n = len(P)
    best = None
    for perm in itertools.permutations(range(1, n)):
        order = [0] + list(perm)
        if is_simple_polygon(P, order):
            a = twice_area(P, order)
            best = a if best is None else min(best, a)
    return best


class TestEquivalenceClasses(unittest.TestCase):  # ← BLACK-BOX: eşdeğerlik sınıfları + sınır değerler (7 test)
    def test_invalid_input_too_few_points(self):          # invalid class  ← 0, 1, 2 nokta → hata vermeli
        for P in ([], [(0, 0)], [(0, 0), (5, 1)]):
            with self.assertRaises(ValueError):
                greedy_carving(P)

    def test_triangle_n3(self):                            # boundary value  ← n = 3 üçgen, alan 35 (2 katı 70)
        P = np.array([(0, 0), (10, 0), (3, 7)])
        order = greedy_carving(P)
        check_valid(self, P, order)
        self.assertEqual(twice_area(P, order), 70)

    def test_convex_position(self):                        # no interior pt  ← bütün noktalar hull üstünde → hull dönmeli
        k = 12
        P = np.array([(int(1000 * np.cos(2 * np.pi * i / k)) + 2000,
                       int(1000 * np.sin(2 * np.pi * i / k)) + 2000)
                      for i in range(k)])
        self.assertTrue(in_general_position(P))
        order = greedy_carving(P)
        check_valid(self, P, order)
        # the only polygonization of a convex point set is its hull
        self.assertEqual(twice_area(P, order), twice_area(P, convex_hull(P)))

    def test_one_interior_point(self):                     # n = 4, 1 inside  ← 1 iç nokta → optimal olmalı
        P = np.array([(0, 0), (10, 0), (5, 9), (5, 3)])
        order = greedy_carving(P)
        check_valid(self, P, order)
        self.assertEqual(twice_area(P, order), exhaustive_min_area(P))

    def test_square_with_interior(self):                   # n = 5  ← kare + 1 nokta → optimal olmalı
        P = np.array([(0, 0), (10, 1), (11, 10), (1, 11), (4, 6)])
        order = greedy_carving(P)
        check_valid(self, P, order)
        self.assertEqual(twice_area(P, order), exhaustive_min_area(P))

    def test_coordinate_extremes(self):                    # boundary value  ← uç koordinatlar 0 ve 10⁶
        M = 10**6
        P = np.array([(0, 0), (M, 1), (M - 1, M), (1, M - 2), (M // 2, M // 3),
                      (M // 3, M // 2 + 7), (2 * M // 3 + 1, 2 * M // 3)])
        self.assertTrue(in_general_position(P))
        check_valid(self, P, greedy_carving(P))

    def test_clustered_points(self):                       # dense cluster  ← kümelenmiş noktalar (sadece geçerlilik)
        rng = np.random.default_rng(5)
        P = generate_instance(60, coord_max=10**6, seed=11)
        P[:30] = P[:30] // 50 + 400_000                    # squeeze half
        while not in_general_position(P):
            P[:30] += rng.integers(0, 3, size=(30, 2))
        check_valid(self, P, greedy_carving(P))


class TestRandomOracle(unittest.TestCase):  # ← RASTGELE + ORACLE (3 test)
    def test_against_bruteforce_small(self):  # ← OPT ≤ GMTC ≤ hull (n = 3..9)
        for n in range(3, 10):
            for seed in range(15):
                P = generate_instance(n, seed=100 * n + seed)
                order = greedy_carving(P)
                check_valid(self, P, order)
                _, opt = brute_force_map(P)
                a = twice_area(P, order)
                self.assertGreaterEqual(a, opt)                    # >= OPT
                self.assertLessEqual(a, twice_area(P, convex_hull(P)))

    def test_bruteforce_matches_exhaustive(self):  # ← brute force = bağımsız permütasyon araması
        for n in range(3, 8):
            for seed in range(5):
                P = generate_instance(n, seed=7 * n + seed)
                order, opt = brute_force_map(P)
                check_valid(self, P, order)
                self.assertEqual(opt, exhaustive_min_area(P))

    def test_random_medium_and_large(self):  # ← orta ve büyük n'de geçerlilik
        for n, reps in ((20, 20), (100, 10), (500, 4), (1500, 2)):
            for seed in range(reps):
                P = generate_instance(n, seed=10_000 + 31 * n + seed)
                order = greedy_carving(P)
                check_valid(self, P, order)
                self.assertLessEqual(twice_area(P, order),
                                     twice_area(P, convex_hull(P)))


class TestMetamorphic(unittest.TestCase):  # ← METAMORFİK (4 test)
    def setUp(self):
        self.P = generate_instance(80, coord_max=10**5, seed=42)
        self.order = greedy_carving(self.P)
        self.area = twice_area(self.P, self.order)

    def test_translation(self):  # ← kaydır → alan aynı
        Q = self.P + np.array([12345, 678])
        self.assertEqual(twice_area(Q, greedy_carving(Q)), self.area)

    def test_rotation_90(self):  # ← 90° döndür → alan aynı
        Q = np.stack([-self.P[:, 1], self.P[:, 0]], axis=1) + 10**5
        self.assertEqual(twice_area(Q, greedy_carving(Q)), self.area)

    def test_scaling(self):  # ← ×3 büyüt → alan ×9
        Q = self.P * 3
        self.assertEqual(twice_area(Q, greedy_carving(Q)), 9 * self.area)

    def test_input_permutation(self):  # ← sırayı karıştır → alan aynı
        perm = np.random.default_rng(1).permutation(len(self.P))
        Q = self.P[perm]
        order = greedy_carving(Q)
        check_valid(self, Q, order)
        self.assertEqual(twice_area(Q, order), self.area)


class TestWhiteBoxRepairPhase(unittest.TestCase):  # ← WHITE-BOX (6 test): her dalı çalıştır
    def test_forced_repair_from_hull(self):  # ← max_carvings = 0: hiç oyma yok, hepsi repair'e
        # max_carvings=0 skips carving: every interior point goes through
        # Phase 2 (nearest-edge insertion) + Phase 3 (untangling).
        for n in (5, 30, 200):
            P = generate_instance(n, seed=n)
            order, st = greedy_carving(P, return_stats=True, max_carvings=0)
            check_valid(self, P, order)
            self.assertTrue(st["stuck"])

    def test_partial_carving_then_repair(self):  # ← 40 oymadan sonra repair
        P = generate_instance(150, seed=9)
        order, st = greedy_carving(P, return_stats=True, max_carvings=40)
        check_valid(self, P, order)
        self.assertEqual(st["carved"], 40)

    def test_untangle_removes_crossings(self):  # ← kelebek şekli 2-opt ile düzeliyor mu?
        # a self-crossing "bow-tie" cycle: 0-1-2-3 with edges 0-1 and 2-3 crossing
        P = np.array([(0, 0), (10, 10), (10, 0), (0, 11)])
        cyc = [0, 1, 2, 3]
        self.assertFalse(is_simple_polygon(P, cyc))
        out, flips = untangle(P, cyc, [(0, 1), (1, 2), (2, 3), (3, 0)])
        self.assertTrue(is_simple_polygon(P, out))
        self.assertGreaterEqual(flips, 1)

    def test_insert_nearest_edge(self):  # ← en yakın kenara ekleme doğru kenarı seçiyor mu?
        P = np.array([(0, 0), (100, 0), (100, 100), (0, 100), (50, 3)])
        cyc, new = insert_nearest_edge(P, [0, 1, 2, 3], [4])
        self.assertEqual(cyc, [0, 4, 1, 2, 3])
        self.assertEqual(new, [(0, 4), (4, 1)])

    def test_trace_each_step_removes_its_triangle(self):  # ← her oymada alan TAM üçgen kadar azalıyor mu?
        # white-box: replay the carving trace; after every step the polygon
        # must stay simple and its area must drop by exactly area(a,q,b)
        P = generate_instance(60, seed=4)
        trace = []
        order, st = greedy_carving(P, return_stats=True, trace=trace)
        cur = list(convex_hull(P))
        prev = twice_area(P, cur)
        last_tri = None
        for (a, q, b) in trace:
            i = cur.index(a)
            self.assertEqual(cur[(i + 1) % len(cur)], b)   # (a,b) is an edge
            cur = cur[:i + 1] + [q] + cur[i + 1:]
            self.assertTrue(is_simple_polygon(P, cur))
            tri = twice_area(P, [a, q, b])
            self.assertEqual(prev - twice_area(P, cur), tri)
            prev = twice_area(P, cur)
        self.assertEqual(len(trace), st["carved"])
        if not st["stuck"]:
            self.assertEqual(twice_area(P, order), prev)

    def test_natural_stuck_instances(self):  # ← gerçekten takılan örnekler
        # instances on which carving really gets stuck (found by search)
        found = 0
        for seed in range(1000, 1012):
            P = generate_instance(200, seed=seed)
            order, st = greedy_carving(P, return_stats=True)
            check_valid(self, P, order)
            found += st["stuck"]
        self.assertGreater(found, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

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


def build_cross_table(pts):  # ← KESİŞME TABLOSU: hangi kenar hangi kenarı kesiyor, baştan hesapla. Θ(n⁴)
    """cross[e][f] for edge ids e = i*n + j.  O(n^4) time/space."""
    n = len(pts)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j]  # ← bütün yönlü kenarlar (i, j)
    table = {}
    for (i, j) in edges:  # ← her kenar için
        row = set()
        for (k, l) in edges:  # ← her kenarla karşılaştır
            if len({i, j, k, l}) == 4 and segments_cross(pts[i], pts[j], pts[k], pts[l]):  # ← 4 uç farklı mı ve gerçekten kesişiyorlar mı?
                row.add(k * n + l)  # ← kesişen kenarı ekle
                row.add(l * n + k)  # ← ters yönünü de ekle
        table[i * n + j] = row  # ← kenar numarası = i*n + j
    return table


def brute_force_map(points, return_stats=False):  # ← KESİN ALGORİTMA: brute force + backtracking
    pts = [(int(x), int(y)) for x, y in points]
    n = len(pts)
    if n < 3:  # ← 3'ten az nokta → hata
        raise ValueError("need at least 3 points")
    cross = build_cross_table(pts)  # ← kesişme tablosunu BİR KEZ kur

    best = [None, None]          # [twice_area, order]
    path = [0]  # ← yol hep 0'dan başlar
    used = [False] * n  # ← hangi noktalar kullanıldı
    used[0] = True
    edges = []                   # edge ids of the current path, in order
    stats = {"nodes": 0, "leaves": 0, "simple_polygons": 0}

    def dfs(last):  # ← DFS: yolu bir nokta uzatan recursive fonksiyon (last = yolun son noktası)
        stats["nodes"] += 1
        if len(path) == n:  # ← bütün noktalar kullanıldı mı? → TAM ÇOKGEN
            stats["leaves"] += 1
            if path[1] > path[-1]:          # orientation symmetry breaking  ← SİMETRİ: ters yönlü kopyayı atla
                return
            close = last * n + 0  # ← kapanış kenarı: son nokta → 0
            bad = cross[close]  # ← kapanış kenarını kesen kenarlar
            # closing edge must not cross any path edge except the first
            # and the last one (they share an endpoint with it)
            for f in edges[1:-1]:  # ← ilk ve son kenar hariç her yol kenarı
                if f in bad:
                    return  # ← kapanış kenarı kesiyor → geçersiz
            stats["simple_polygons"] += 1  # ← geçerli çokgen bulundu
            a2 = twice_area(pts, path)  # ← ALAN (shoelace, 2 katı)
            if best[0] is None or a2 < best[0]:  # ← şimdiye kadarki EN KÜÇÜK mü?
                best[0] = a2  # ← EN İYİYİ SAKLA (min)
                best[1] = list(path)  # ← sıranın kopyasını sakla
            return
        for v in range(1, n):  # ← sıradaki nokta olarak HER noktayı dene
            if used[v]:  # ← zaten kullanıldıysa
                continue  # ← atla
            e = last * n + v  # ← yeni kenar: last → v
            bad = cross[e]  # ← bu kenarı kesen kenarlar (tablodan)
            ok = True
            for f in edges[:-1]:            # last path edge shares 'last'  ← PRUNING: yoldaki bir kenar yeni kenarı kesiyor mu?
                if f in bad:
                    ok = False
                    break
            if not ok:
                continue  # ← kesişiyorsa v'yi ATLA (bu dalın altına inme)
            used[v] = True  # ← v'yi kullanıldı yap
            path.append(v)  # ← v'yi yola ekle
            edges.append(e)  # ← yeni kenarı listeye ekle
            dfs(v)  # ← DERİNE İN (recursive çağrı)
            edges.pop()  # ← BACKTRACKING: kenarı geri çıkar
            path.pop()  # ← BACKTRACKING: noktayı geri çıkar
            used[v] = False  # ← BACKTRACKING: kullanılmadı yap → sıradaki v denenecek

    dfs(0)  # ← aramayı 0'dan başlat
    order, a2 = best[1], best[0]  # ← best = KESİN OPTİMUM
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

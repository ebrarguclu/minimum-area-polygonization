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


def greedy_carving(points, return_stats=False, max_carvings=None, trace=None):  # ← ANA FONKSİYON: noktaları alır, çokgenin köşe sırasını döndürür
    """Return the vertex order (list of point indices, counter-clockwise for
    the carving phase) of a simple polygon through all points.
    return_stats : also return a dict of counters
    max_carvings : stop carving early (testing the repair phase only)
    trace        : optional list; receives (a, q, b) for every carving step
    """
    P = np.asarray(points, dtype=np.int64)  # ← noktaları numpy dizisine çevir
    n = len(P)
    if n < 3:  # ← 3'ten az nokta varsa çokgen olmaz → hata
        raise ValueError("need at least 3 points")
    X = P[:, 0]
    Y = P[:, 1]

    hull = convex_hull(P)  # ← BAŞLANGIÇ: convex hull (lastik bant)
    h = len(hull)
    nxt = np.full(n, -1, dtype=np.int64)  # ← nxt[v] = v'den SONRAKİ köşe (bağlı liste)
    on_poly = np.zeros(n, dtype=bool)  # ← on_poly[v] = v çitte mi?
    for i in range(h):  # ← hull köşelerini sırayla birbirine bağla
        nxt[hull[i]] = hull[(i + 1) % h]
        on_poly[hull[i]] = True
    prv = np.full(n, -1, dtype=np.int64)  # ← prv[v] = v'den ÖNCEKİ köşe
    prv[nxt[hull]] = hull
    remaining = ~on_poly  # ← remaining = hâlâ İÇERİDE olan noktalar

    heap = []  # ← aday üçgenler burada (max-heap)
    stats = {"hull_size": h, "pushed": 0, "popped": 0, "rejected": 0,
             "carved": 0, "stuck": False, "left_at_stuck": 0, "flips": 0}

    def push_candidates(a, b):  # ← STAIRCASE: a→b kenarı için içi BOŞ üçgenleri bulup heap'e atar
        """All q that form an EMPTY triangle with edge a->b (left side)."""
        R = np.flatnonzero(remaining)  # ← içerideki noktalar
        if R.size == 0:  # ← içeride nokta yoksa yapacak bir şey yok
            return
        ax, ay, bx, by = X[a], Y[a], X[b], Y[b]
        rx, ry = X[R], Y[R]
        cr = (bx - ax) * (ry - ay) - (by - ay) * (rx - ax)   # 2*area, exact  ← çapraz çarpım: >0 → nokta kenarın İÇ tarafında; değeri = üçgen alanının 2 katı
        m = cr > 0  # ← sadece iç taraftaki noktalar (şart i)
        if not m.any():
            return
        L, crL, rx, ry = R[m], cr[m], rx[m], ry[m]  # ← iç taraftaki noktaları ayır
        th_a = np.arctan2(crL, (bx - ax) * (rx - ax) + (by - ay) * (ry - ay))  # ← α = a köşesindeki açı
        th_b = np.arctan2(crL, (ax - bx) * (rx - bx) + (ay - by) * (ry - by))  # ← β = b köşesindeki açı
        order = np.argsort(th_a, kind="stable")  # ← noktaları α'ya göre küçükten büyüğe sırala
        tb = th_b[order]
        run_min = np.minimum.accumulate(tb)  # ← şimdiye kadarki en küçük β
        is_min = np.empty(tb.size, dtype=bool)
        is_min[0] = True
        is_min[1:] = tb[1:] < run_min[:-1]  # ← β'sı kendinden öncekilerin hepsinden küçükse → üçgeni BOŞ
        for k in order[is_min]:  # ← bütün boş üçgenler için:
            heapq.heappush(heap, (-int(crL[k]), int(a), int(b), int(L[k])))  # ← heap'e ekle. Alan EKSİ: Python heap'i en küçüğü verir → en büyük alan öne geçer
        stats["pushed"] += int(is_min.sum())

    cache = {"version": -1}  # ← kenar koordinatlarını önbellekte tut (hız için)
    version = [0]                             # bumped after every carving  ← her kesimde 1 artar → önbellek yenilenir

    def boundary_edges():  # ← çitin bütün kenarlarının koordinatları
        """Coordinates of all current polygon edges (cached per version)."""
        if cache["version"] != version[0]:  # ← sadece bir kesim olduysa yeniden hesapla
            U = np.flatnonzero(on_poly)
            V = nxt[U]
            cache.update(version=version[0], U=U, V=V,
                         ux=X[U], uy=Y[U], vx=X[V], vy=Y[V])
        return cache

    def crosses_boundary(q, v):  # ← YENİ KENAR q–v çitin herhangi bir kenarını kesiyor mu? O(n)
        """Does the segment (q, v) cross an edge not incident to vertex v?
        (q is an unused interior point, v a polygon vertex.)"""
        c = boundary_edges()
        qx, qy, px, py = X[q], Y[q], X[v], Y[v]
        ux, uy, wx, wy = c["ux"], c["uy"], c["vx"], c["vy"]
        d1 = np.sign((px - qx) * (uy - qy) - (py - qy) * (ux - qx))  # ← her kenar için 4 yön testi, numpy ile hepsine birden
        d2 = np.sign((px - qx) * (wy - qy) - (py - qy) * (wx - qx))
        d3 = np.sign((wx - ux) * (qy - uy) - (wy - uy) * (qx - ux))
        d4 = np.sign((wx - ux) * (py - uy) - (wy - uy) * (px - ux))
        hit = (d1 * d2 < 0) & (d3 * d4 < 0)  # ← uçlar karşılıklı farklı taraflardaysa → kesişiyor
        # edges incident to v never cross (q,v) properly: their orientation
        # value d3/d4 at v is 0, so they are excluded automatically.
        return bool(hit.any())  # ← en az bir kenar kesiyorsa True

    def is_valid(a, b, q):  # ← POP KONTROLÜ: bu üçgen hâlâ kesilebilir mi? (evet/hayır)
        if not remaining[q] or nxt[a] != b:  # ← (1) UCUZ, O(1): q zaten çitte mi? a–b kenarı hâlâ var mı?
            return False                      # edge or point already gone  ← artık geçersiz → at
        # (ii) new edges a-q and q-b must not cross the boundary
        if crosses_boundary(q, a) or crosses_boundary(q, b):  # ← (2) yeni kenarlar a–q ve q–b çiti kesiyor mu? O(n)
            return False  # ← kesiyorsa geçersiz
        # (iii) emptiness of triangle abq w.r.t. other unused points
        R = np.flatnonzero(remaining)  # ← (3) savunma kontrolü: üçgenin içinde başka iç nokta var mı?
        R = R[R != q]
        if R.size:
            rx, ry = X[R], Y[R]
            inside = ((X[b] - X[a]) * (ry - Y[a]) - (Y[b] - Y[a]) * (rx - X[a]) > 0) & \
                     ((X[q] - X[b]) * (ry - Y[b]) - (Y[q] - Y[b]) * (rx - X[b]) > 0) & \
                     ((X[a] - X[q]) * (ry - Y[q]) - (Y[a] - Y[q]) * (rx - X[q]) > 0)  # ← nokta üç kenarın da SOLUNDAYSA üçgenin içindedir
            if inside.any():
                return False  # ← HİÇ ÇALIŞMAYAN TEK SATIR: staircase boşluğu zaten garanti ediyor
        return True  # ← üç kontrol de geçti → GEÇERLİ

    for i in range(h):  # ← hull'ın her kenarı için
        push_candidates(hull[i], hull[(i + 1) % h])  # ← ilk aday üçgenleri heap'e ekle

    left = int(remaining.sum())  # ← içeride kalan nokta sayısı
    while left > 0:  # ← ANA DÖNGÜ (AÇGÖZLÜ KISIM): içeride nokta kaldıkça
        if not heap:  # ← heap boşaldı ama içeride nokta var →
            break                             # no valid move exists: stuck  ← TAKILDI → döngüden çık, repair'e git
        if max_carvings is not None and stats["carved"] >= max_carvings:  # ← sadece testler için: oymayı erken durdur
            break                             # (used only by the unit tests)
        neg_area, a, b, q = heapq.heappop(heap)  # ← AÇGÖZLÜ SEÇİM: heap'ten EN BÜYÜK aday üçgeni al
        stats["popped"] += 1
        if not is_valid(a, b, q):  # ← hâlâ geçerli mi?
            stats["rejected"] += 1
            continue  # ← geçersizse at, sıradakine geç (LAZY DELETION)
        # carve triangle abq: a -> q -> b
        nxt[a] = q; prv[q] = a  # ← KES: a → q
        nxt[q] = b; prv[b] = q  # ← q → b   (a–b kenarı gitti, a–q ve q–b geldi)
        on_poly[q] = True  # ← q artık çitte
        remaining[q] = False  # ← q artık içeride değil
        version[0] += 1  # ← önbelleği yenile
        left -= 1  # ← içeride bir nokta azaldı
        stats["carved"] += 1
        if trace is not None:
            trace.append((int(a), int(q), int(b)))  # ← testler ve şekiller için adımı kaydet
        push_candidates(a, q)  # ← yeni kenar a–q için aday üçgenler (staircase)
        push_candidates(q, b)  # ← yeni kenar q–b için aday üçgenler (staircase)

    order = [int(hull[0])]  # ← nxt'yi takip ederek köşe sırasını çıkar
    v = int(nxt[hull[0]])
    while v != hull[0]:
        order.append(v)
        v = int(nxt[v])

    if left > 0:  # ← içeride nokta kaldıysa (TAKILDIYSA) → REPAIR
        # ---- Phase 2 + 3 (only when stuck): insert & untangle -----------
        stats["stuck"] = True
        stats["left_at_stuck"] = left
        rest = [int(i) for i in np.flatnonzero(remaining)]  # ← kalan noktalar
        order, new_edges = insert_nearest_edge(P, order, rest)  # ← FAZ 2: kalan noktaları en yakın kenara ekle
        order, stats["flips"] = untangle(P, order, new_edges)  # ← FAZ 3: kesişmeleri 2-opt ile çöz

    if return_stats:
        return order, stats
    return order


# ----------------------------------------------------------------------
# Repair phase (used only when no valid carving move exists)
# ----------------------------------------------------------------------
def insert_nearest_edge(P, order, rest):  # ← FAZ 2: her kalan noktayı EN YAKIN kenarın arasına ekle
    """Phase 2: insert every remaining point q into the cycle edge that is
    closest to q (classic insertion heuristic).  The cycle may now cross
    itself, but every crossing involves one of the returned new edges."""
    X = P[:, 0].astype(np.float64)
    Y = P[:, 1].astype(np.float64)
    cyc = list(order)
    new_edges = []
    for q in rest:  # ← her kalan nokta q için:
        A = np.array(cyc)  # ← bütün kenarların başlangıç noktaları
        B = np.roll(A, -1)
        ax, ay, bx, by = X[A], Y[A], X[B], Y[B]
        dx, dy = bx - ax, by - ay
        t = ((X[q] - ax) * dx + (Y[q] - ay) * dy) / (dx * dx + dy * dy)  # ← q'nun her kenar üstüne izdüşümü
        t = np.clip(t, 0.0, 1.0)  # ← kenarın dışına taşmasın (0..1 arası)
        d2 = (ax + t * dx - X[q]) ** 2 + (ay + t * dy - Y[q]) ** 2  # ← q'nun her kenara uzaklığı (karesi)
        k = int(np.argmin(d2))  # ← EN YAKIN kenar
        a, b = cyc[k], cyc[(k + 1) % len(cyc)]
        cyc.insert(k + 1, q)  # ← q'yu o kenarın arasına ekle
        new_edges += [(a, q), (q, b)]  # ← yeni kenarlar = şüpheli (kesişebilir)
    return cyc, new_edges


def untangle(P, order, suspects):  # ← FAZ 3: 2-opt ile KESİŞMELERİ ÇÖZ
    """Phase 3: 2-opt untangling (van Leeuwen & Schoone 1981).
    While some suspect edge crosses another edge, replace the two crossing
    edges (c_i,c_i+1), (c_j,c_j+1) by (c_i,c_j), (c_i+1,c_j+1), i.e. reverse
    c_i+1..c_j.  Each move strictly shortens the perimeter, so the loop
    terminates (at most O(n^3) moves) with a simple polygon.
    Invariant: every crossing pair contains an edge of `suspects`."""
    X, Y = P[:, 0], P[:, 1]
    cyc = np.array(order, dtype=np.int64)
    m = len(cyc)
    pos = np.empty(len(P), dtype=np.int64)  # ← pos[v] = v döngüde kaçıncı sırada
    pos[cyc] = np.arange(m)
    stack = list(suspects)  # ← kontrol edilecek şüpheli kenarlar
    flips = 0
    while stack:  # ← şüpheli kenar kaldıkça:
        u, v = stack.pop()
        i, j = int(pos[u]), int(pos[v])
        if (i + 1) % m == j:
            pass
        elif (j + 1) % m == i:
            i, j = j, i
        else:
            continue                          # edge no longer in the cycle  ← kenar artık döngüde yok → atla
        A = cyc
        B = np.roll(cyc, -1)
        keep = (A != u) & (A != v) & (B != u) & (B != v)  # ← u veya v'ye bağlı kenarlar hariç
        ux, uy, vx, vy = X[u], Y[u], X[v], Y[v]
        cx, cy, dx_, dy_ = X[A], Y[A], X[B], Y[B]
        d1 = np.sign((vx - ux) * (cy - uy) - (vy - uy) * (cx - ux))  # ← 4 yön testi (bütün kenarlara birden)
        d2 = np.sign((vx - ux) * (dy_ - uy) - (vy - uy) * (dx_ - ux))
        d3 = np.sign((dx_ - cx) * (uy - cy) - (dy_ - cy) * (ux - cx))
        d4 = np.sign((dx_ - cx) * (vy - cy) - (dy_ - cy) * (vx - cx))
        hit = np.flatnonzero(keep & (d1 * d2 < 0) & (d3 * d4 < 0))  # ← u–v'yi KESEN kenarlar
        if hit.size == 0:  # ← kesişme yok →
            continue  # ← sıradaki şüpheli kenara geç
        k = int(hit[0])
        s, t = sorted((i, k))                 # edges start at positions s < t  ← kesişen iki kenarın yeri
        seg = cyc[s + 1:t + 1][::-1].copy()   # reverse c_{s+1} .. c_t  ← aradaki kısmı TERS ÇEVİR (2-opt hamlesi)
        cyc[s + 1:t + 1] = seg
        pos[seg] = np.arange(s + 1, t + 1)
        flips += 1  # ← hamle sayısı
        stack.append((int(cyc[s]), int(cyc[s + 1])))  # ← oluşan yeni kenarı kontrol listesine ekle
        stack.append((int(cyc[t]), int(cyc[(t + 1) % m])))  # ← oluşan diğer yeni kenarı da ekle
    return [int(c) for c in cyc], flips  # ← artık kesişme yok → basit çokgen

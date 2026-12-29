"""Barang tersering dengan sedikit penghitung, dan hitungan pada jendela waktu yang bergeser"""
from collections import Counter, deque
import numpy as np
from data_ritel import muat

def misra(aliran, k):
    """Paling banyak k penghitung; bila penuh, semuanya dikurangi satu."""
    C = {}
    for x in aliran:
        if x in C: C[x] += 1
        elif len(C) < k: C[x] = 1
        else: C = {y: c - 1 for y, c in C.items() if c > 1}
    return C
class Jendela:
    """Banyaknya kejadian pada N langkah terakhir, disimpan sebagai kotak berukuran pangkat dua."""
    def __init__(s, N, r=2): s.N, s.r, s.t, s.K = N, r, 0, deque()               # kotak: (waktu kejadian terakhir, ukuran), terbaru di depan
    def tambah(s, bit):
        s.t += 1
        while s.K and s.K[-1][0] <= s.t - s.N: s.K.pop()
        if not bit: return
        s.K.appendleft((s.t, 1)); i, u = 0, 1
        while True:
            j = i
            while j < len(s.K) and s.K[j][1] == u: j += 1
            if j - i <= s.r: break
            w = s.K[j - 2][0]; del s.K[j - 1]; s.K[j - 2] = (w, 2 * u); i, u = j - 2, 2 * u
    def hitung(s): return sum(u for _, u in s.K) - (s.K[-1][1] // 2 if s.K else 0)
print("contoh kecil, dua penghitung", misra("ABACADA", 2))
aliran = muat()["kode"].to_list(); n = len(aliran); nyata = Counter(aliran); print(f"kejadian {n}, barang berbeda {len(nyata)}\n\npenghitung              batas   kekurangan terbesar          di atas batas   ditemukan             100 teratas")
atas = {x for x, _ in nyata.most_common(100)}
for k in (50, 200, 1000): C = misra(aliran, k); g = n / (k + 1); wajib = [x for x, c in nyata.items() if c > g]; print(f"{k:10d} {g:18.0f} {max(c - C.get(x, 0) for x, c in nyata.items()):21d} {len(wajib):22d} {sum(x in C for x in wajib):11d} {len(set(sorted(C, key=C.get, reverse=True)[:100]) & atas):23d}")
barang = nyata.most_common(1)[0][0]; bit = np.array([x == barang for x in aliran]); N = 100000; print(f"\nbarang terlaris, jendela {N:,} kejadian terakhir\nkotak seukuran   kotak disimpan   galat rata-rata   galat terbesar   batas teori")
kum = np.r_[0, np.cumsum(bit)]
for r in (2, 4, 8, 16):
    J = Jendela(N, r); G, B = [], []
    for t, b in enumerate(bit, 1):
        J.tambah(b)
        if t >= N and t % 5000 == 0: asli = kum[t] - kum[t - N]; G.append(abs(J.hitung() - asli) / asli); B.append(len(J.K))
    print(f"{r:14d} {np.mean(B):16.0f} {np.mean(G):17.3f} {max(G):16.3f} {1 / (2 * (r - 1)):13.3f}")
print("\nlaju barang terlaris per 1.000 kejadian, tiga cara mengingat"); luruh, e = .5 ** (1 / 30000), 0.; print("kejadian ke-   sejak awal   jendela 100.000   luruh, paruh 30.000")
for t, b in enumerate(bit, 1):
    e = luruh * e + (1 - luruh) * b
    if t % 150000 == 0: print(f"{t:12d} {1000 * kum[t] / t:12.2f} {1000 * (kum[t] - kum[t - N]) / N:17.2f} {1000 * e / (1 - luruh ** t):21.2f}")

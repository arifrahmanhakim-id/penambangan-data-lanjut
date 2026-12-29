"""Meringkas aliran yang tidak muat disimpan: waduk sampel, hitungan sketsa, saringan Bloom, dan HyperLogLog."""
from collections import Counter
import hashlib
import numpy as np
from data_ritel import muat

aliran = muat()["kode"].to_list(); nyata = Counter(aliran); n = len(aliran); a = np.random.default_rng(7)
sidik = {k: int.from_bytes(hashlib.sha256(k.encode()).digest()[:16], "big") for k in nyata}; S = [sidik[k] for k in aliran]
def waduk(aliran, m):
    """Setiap kejadian berpeluang sama untuk tersimpan."""
    isi = []
    for t, x in enumerate(aliran, 1):
        if len(isi) < m: isi.append(x)
        elif (j := a.integers(t)) < m: isi[j] = x
    return isi
print(f"kejadian {n}, barang berbeda {len(nyata)}")
r = Counter(waduk(aliran, 5000)); atas = nyata.most_common(3); print("\nwaduk 5.000 kejadian        sebenarnya   taksiran"); [print(f"barang tersering ke-{i + 1:<8} {c:10d} {r[k] / 5000 * n:10.0f}") for i, (k, c) in enumerate(atas)]
def sketsa(lebar, dalam=4):
    """Setiap baris mencatat barang pada satu kotak; taksirannya kotak terkecil."""
    T = np.zeros((dalam, lebar), int); K = {k: [(h >> (32 * d)) % 2 ** 32 % lebar for d in range(dalam)] for k, h in sidik.items()}
    for d in range(dalam): T[d] = np.bincount([K[k][d] for k in aliran], minlength=lebar)
    return {k: min(T[d, K[k][d]] for d in range(dalam)) for k in nyata}
print("\nsketsa 4 baris   angka disimpan   kelebihan tengah   20 teratas benar")
for lebar in (500, 2000, 8000): q = sketsa(lebar); b = {k for k, _ in nyata.most_common(20)}; t = set(sorted(q, key=q.get, reverse=True)[:20]); print(f"lebar {lebar:<10d} {4 * lebar:14d} {np.median([q[k] - nyata[k] for k in nyata]):18.0f} {len(b & t):18d}")
print("\nsaringan Bloom, 2.000 barang disimpan\nbit per barang   fungsi   salah mengaku ada   rumus")
K = list(nyata); ada, luar = K[:2000], K[2000:]
for bit in (4, 8, 12):
    m, h = bit * 2000, max(1, round(bit * np.log(2))); f = lambda x: [int.from_bytes(hashlib.sha256(f"{i}{x}".encode()).digest()[:8], "big") % m for i in range(h)]; B = np.zeros(m, bool)
    for x in ada: B[f(x)] = True
    assert all(B[f(x)].all() for x in ada); print(f"{bit:14d} {h:8d} {np.mean([B[f(x)].all() for x in luar]):19.3f} {(1 - np.exp(-h * 2000 / m)) ** h:7.3f}")
print("\nHyperLogLog, barang berbeda sebenarnya", len(nyata), "\nkotak   taksiran   galat baku menurut rumus")
for p in (6, 8, 10, 12):
    m = 2 ** p; M = np.zeros(m, int)
    for h in sidik.values(): w = h >> p; M[h % m] = max(M[h % m], (w & -w).bit_length())
    E = .7213 / (1 + 1.079 / m) * m * m / (2.0 ** -M).sum(); V = (M == 0).sum(); E = m * np.log(m / V) if E <= 2.5 * m and V else E; print(f"{m:5d} {E:10.0f} {1.04 / np.sqrt(m):15.3f}")

"""Menduga gambar sebab dari data saja dengan algoritma PC, lalu mengukur kekeliruannya"""
from itertools import combinations
import numpy as np
from scipy.stats import norm

NAMA = ["usia", "olahraga", "berat", "tekanan", "obat", "stroke"]; ARAH = [(0, 1), (0, 3), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)]; p = len(NAMA)
def dunia(n, a, kuat=.5):
    """Setiap kolom = jumlah penyebabnya dikali kekuatan, ditambah derau."""
    X = np.zeros((n, p)); tanda = {(0, 1): -1, (1, 2): -1, (4, 5): -1}
    for j in range(p): X[:, j] = sum(kuat * tanda.get((i, j), 1) * X[:, i] for i, k in ARAH if k == j) + a.normal(size=n)
    return X
def parsial(C, i, j, S):
    """Korelasi i dan j setelah kolom pada S dikendalikan."""
    q = np.linalg.inv(C[np.ix_([i, j, *S], [i, j, *S])])
    return -q[0, 1] / np.sqrt(q[0, 0] * q[1, 1])
def pc(X, alfa=.01):
    """Tautan dihapus bila kedua ujungnya bebas setelah sekumpulan kolom dikendalikan."""
    n, C = len(X), np.corrcoef(X.T); T = {i: set(range(p)) - {i} for i in range(p)}; pisah = {}; uji = 0
    for besar in range(p - 1):
        for i, j in combinations(range(p), 2):
            if j not in T[i]: continue
            for S in {s for x, y in ((i, j), (j, i)) for s in combinations(sorted(T[x] - {y}), besar)}:
                uji += 1; r = parsial(C, i, j, S)
                if abs(np.arctanh(r)) * np.sqrt(n - besar - 3) < norm.ppf(1 - alfa / 2): T[i].discard(j); T[j].discard(i); pisah[i, j] = pisah[j, i] = set(S); break
    A = set()                                                # arah dari tumbukan, lalu aturan pertama dan kedua Meek
    for k in range(p):
        for i, j in combinations(sorted(T[k]), 2):
            if j not in T[i] and k not in pisah[i, j]: A |= {(i, k), (j, k)}
    berubah = True
    while berubah:
        berubah = False
        for i in range(p):
            for j in T[i]:
                if (i, j) in A or (j, i) in A: continue
                if any((k, i) in A and j not in T[k] for k in T[i]) or any((i, k) in A and (k, j) in A for k in T[i] & T[j]): A.add((i, j)); berubah = True
    return T, A, uji
x = np.array([[1, .6, .36], [.6, 1, .6], [.36, .6, 1]]); print(f"contoh kecil, korelasi {x[0, 2]:.2f}, parsial setelah kolom tengah dikendalikan {parsial(x, 0, 2, (1,)) + 0:.2f}")
if __name__ == "__main__":
    benar = {frozenset(e) for e in ARAH}; print("\nbaris    tautan benar ditemukan   tautan palsu   arah benar   arah terbalik")
    for n in (100, 300, 1000, 10000):
        H = []
        for s in range(50): T, A, _ = pc(dunia(n, np.random.default_rng(s))); L = {frozenset((i, j)) for i in T for j in T[i]}; H.append((len(L & benar), len(L - benar), len(A & set(ARAH)), len({(j, i) for i, j in A} & set(ARAH))))
        H = np.mean(H, 0); print(f"{n:5d} {H[0]:17.1f} dari 7 {H[1]:14.2f} {H[2]:12.1f} {H[3]:15.2f}")
    X = dunia(10000, np.random.default_rng(7)); T, A, uji = pc(X); print(f"\n10.000 baris, {uji} uji"); print("; ".join(f"{NAMA[i]} -> {NAMA[j]}" if (i, j) in A else f"{NAMA[i]} -- {NAMA[j]}" for i, j in combinations(range(p), 2) if j in T[i] and (j, i) not in A) + "".join("; " + f"{NAMA[j]} -> {NAMA[i]}" for i, j in combinations(range(p), 2) if (j, i) in A))
    print("\nkolom tekanan tidak tercatat"); Y = np.delete(X, 3, 1); N2 = [x for i, x in enumerate(NAMA) if i != 3]; p = 5; T, A, _ = pc(Y); print("tautan: " + ", ".join(f"{N2[i]}-{N2[j]}" for i, j in combinations(range(p), 2) if j in T[i])); p = 6

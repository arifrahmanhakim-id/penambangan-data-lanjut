"""Membandingkan bentuk deret: jarak Euclid, dynamic time warping, dan pencarian potongan yang ganjil."""
import numpy as np
import polars as pl
from numba import njit
from data_udara import DATA

@njit
def dtw(a, b, lebar):
    n = len(a); D = np.full((n + 1, n + 1), np.inf); D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - lebar), min(n, i + lebar) + 1):
            D[i, j] = (a[i - 1] - b[j - 1]) ** 2 + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    return np.sqrt(D[n, n])
@njit
def tetangga(L, U, lebar):
    h = np.zeros(len(U), np.int64)
    for u in range(len(U)):
        t = np.inf
        for l in range(len(L)):
            d = dtw(U[u], L[l], lebar)
            if d < t: t, h[u] = d, l
    return h
def baku(X): return (X - X.mean(-1, keepdims=True)) / (X.std(-1, keepdims=True) + 1e-9)

x = np.array([0, 0, 1, 3, 1, 0, 0, 0.]); z = np.array([0, 0, 0, 0, 1, 3, 1, 0.])
print("lebar jendela   jarak dua puncak yang bergeser")
for k in (0, 1, 2): print(f"{k:13d} {dtw(x, z, k):18.2f}")

d = pl.read_parquet(DATA / "udara_bersih.parquet").filter(pl.col("station") == "Dongsi").sort("waktu"); X, y, hari = [], [], []
for c, k in enumerate(("O3", "NO2", "PM2.5", "TEMP")):
    V = d[k].to_numpy()[:len(d) // 24 * 24].reshape(-1, 24); ada = ~np.isnan(V.astype(float)).any(1) & (V.std(1) > 0)
    X.append(baku(V[ada].astype(float))); y.append(np.full(ada.sum(), c)); hari.append(np.flatnonzero(ada))
X, y, hari = map(np.concatenate, (X, y, hari)); a = np.random.default_rng(7)
l = a.choice(np.flatnonzero(hari < 1095), 1200, False); u = a.choice(np.flatnonzero(hari >= 1095), 600, False)
print(f"\nmenebak kolom dari bentuk 24 jam, {len(l)} hari latih, {len(u)} hari uji\nukuran jarak              tepat")
for nama, k in (("Euclid", 0), ("DTW, jendela 1 jam", 1), ("DTW, jendela 3 jam", 3), ("DTW, tanpa batas", 24)):
    print(f"{nama:<22} {np.mean(y[l][tetangga(X[l], X[u], k)] == y[u]):8.3f}")

@njit
def profil(P, jarak):
    """Jarak setiap potongan ke potongan lain yang paling mirip, tanpa tumpang tindih."""
    n = len(P); h = np.full(n, np.inf); s = np.zeros(n, np.int64)
    for i in range(n):
        for j in range(i + jarak, n):
            d = ((P[i] - P[j]) ** 2).sum()
            if d < h[i]: h[i], s[i] = d, j
            if d < h[j]: h[j], s[j] = d, i
    return np.sqrt(h), s
q = d.filter(pl.col("waktu").is_between(pl.datetime(2016, 5, 1), pl.datetime(2016, 9, 30, 23))); v = q["O3"].interpolate().to_numpy().astype(float); w = q["waktu"].to_numpy(); m = 72
P = baku(np.lib.stride_tricks.sliding_window_view(v, m)); h, s = profil(P, m); i, j = h.argmin(), h.argmax()
t = lambda k: str(w[k])[:13].replace("T", " pukul ")
print(f"\nozon Mei-September 2016, potongan tiga hari\npaling mirip   {t(i)} dan {t(s[i])}, jarak {h[i]:.2f}\npaling ganjil  {t(j)}, jarak {h[j]:.2f}, nilai tengah semua {np.median(h):.2f}")

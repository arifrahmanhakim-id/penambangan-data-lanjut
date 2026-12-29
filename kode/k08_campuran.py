"""Data yang memuat angka dan kategori: jarak Gower, PAM sederhana, dan pengaruh skala."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.preprocessing import StandardScaler

def gower(A, K):
    """Rata-rata perbedaan setiap kolom, masing-masing antara 0 dan 1."""
    D = np.zeros((len(A), len(A)))
    for a in A.T: D += np.abs(a[:, None] - a) / (a.max() - a.min())
    for k in K.T: D += k[:, None] != k
    return D / (A.shape[1] + K.shape[1])

def pam(D, k, benih=7):
    """K-medoid bergantian: titik pusat selalu berupa baris yang nyata."""
    terbaik = None
    for b in range(10):
        m = np.random.default_rng(benih + b).choice(len(D), k, replace=False)
        for _ in range(50):
            g = D[:, m].argmin(1)
            baru = np.array([np.flatnonzero(g == j)[D[np.ix_(g == j, g == j)].sum(0).argmin()] for j in range(k)])
            if (baru == m).all(): break
            m = baru
        j = D[np.arange(len(D)), m[g]].sum()
        if terbaik is None or j < terbaik[0]: terbaik = (j, g, m)
    return terbaik[1], terbaik[2]

acak = np.random.default_rng(7); n = 300; y = np.repeat([0, 1, 2], n)
usia = np.r_[acak.normal(24, 4, n), acak.normal(41, 6, n), acak.normal(43, 6, n)]
belanja = np.r_[acak.lognormal(5.0, .5, n), acak.lognormal(6.6, .5, n), acak.lognormal(6.6, .5, n)]
kanal = np.r_[acak.choice(3, n, p=(.8, .1, .1)), acak.choice(3, n, p=(.1, .8, .1)), acak.choice(3, n, p=(.1, .1, .8))]
bayar = np.r_[acak.choice(3, n, p=(.7, .2, .1)), acak.choice(3, n, p=(.2, .7, .1)), acak.choice(3, n, p=(.1, .2, .7))]
A, K = np.c_[usia, belanja], np.c_[kanal, bayar]; L = np.c_[usia, np.log(belanja)]
satu = lambda K: np.hstack([np.eye(3)[k] for k in K.T])
km = lambda X: KMeans(3, n_init=10, random_state=7).fit_predict(X)
print("pelanggan rekaan 900, tiga kelompok\ncara                                              ARI")
print(f"{'k-means, angka mentah':<47} {ari(y, km(A)):5.3f}")
print(f"{'k-means, angka diseragamkan':<47} {ari(y, km(StandardScaler().fit_transform(L))):5.3f}")
print(f"{'k-means, angka dan kolom satu-nol':<47} {ari(y, km(np.c_[StandardScaler().fit_transform(L), satu(K)])):5.3f}")
g, m = pam(gower(L, K), 3); print(f"{'k-medoid, jarak Gower':<47} {ari(y, g):5.3f}")
print("\nwakil setiap klaster\nusia   belanja   kanal     bayar")
for i in m: print(f"{usia[i]:4.0f} {belanja[i]:9.0f}   {('aplikasi', 'toko', 'telepon')[kanal[i]]:<9} {('dompet', 'kartu', 'tunai')[bayar[i]]}")

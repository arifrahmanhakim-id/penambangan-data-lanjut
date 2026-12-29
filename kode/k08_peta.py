"""Peta UMAP dapat memperlihatkan kelompok yang sebenarnya tidak ada."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import HDBSCAN
from sklearn.manifold import trustworthiness
from sklearn.preprocessing import StandardScaler
from umap import UMAP
from data_mahasiswa import muat

a = np.random.default_rng(7)
def hitung(X):
    h = HDBSCAN(min_cluster_size=30, copy=True).fit_predict(X)
    return f"{h.max() + 1:3d} klaster"
def jarak(X, i, j):
    return np.sqrt(((X[i] - X[j]) ** 2).sum(1))
Z = StandardScaler().fit_transform(muat()[0])
Z = Z[a.choice(len(Z), 2000, replace=False)] + a.normal(0, 1e-3, (2000, Z.shape[1]))
derau = a.normal(size=(2000, 6))
i, j = a.integers(0, 2000, (2, 20000))
print("peta dengan                 HDBSCAN di               tetangga   korelasi")
print("data        tetangga   ruang asli    peta UMAP    terjaga      jarak")
for nama, X in (("derau acak", derau), ("mahasiswa", Z)):
    for t in (5, 15, 100):
        P = UMAP(n_neighbors=t, min_dist=0.0, random_state=7, n_jobs=1).fit_transform(X)
        print(f"{nama:<12} {t:6d} {hitung(X):>13} {hitung(P):>12} {trustworthiness(X, P, n_neighbors=15):10.3f} {spearmanr(jarak(X, i, j), jarak(P, i, j))[0]:10.3f}", flush=True)

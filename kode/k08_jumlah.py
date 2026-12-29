"""Menentukan banyaknya klaster mahasiswa dengan BIC, siluet, dan kestabilan."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from data_mahasiswa import muat

F, d, hasil = muat()
Z = StandardScaler().fit_transform(F)
a = np.random.default_rng(7)
acak = np.column_stack([a.permutation(k) for k in Z.T])      # hubungan antarkolom dihapus
def stabil(X, k, ulang=20):
    """Rata-rata kesamaan dua pengelompokan dari dua undian separuh data."""
    n = []
    for _ in range(ulang):
        m = [KMeans(k, n_init=3, random_state=int(a.integers(1e6))).fit(X[a.choice(len(X), len(X) // 2, replace=False)]) for _ in "ab"]
        n.append(adjusted_rand_score(m[0].predict(X), m[1].predict(X)))
    return np.mean(n)
print(f"mahasiswa {len(F)}, fitur {F.shape[1]}")
print("k     BIC (ribu)   siluet   kestabilan   siluet acak   kestabilan acak")
for k in range(2, 9):
    bic = GaussianMixture(k, n_init=2, reg_covar=1e-2, random_state=7).fit(Z).bic(Z) / 1000
    s, r = (silhouette_score(X, KMeans(k, n_init=5, random_state=7).fit_predict(X)) for X in (Z, acak))
    print(f"{k:3d} {bic:12.1f} {s:8.3f} {stabil(Z, k):12.3f} {r:13.3f} {stabil(acak, k):17.3f}", flush=True)

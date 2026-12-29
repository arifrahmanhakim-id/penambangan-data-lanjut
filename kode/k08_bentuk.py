"""Tiga metode pada empat bentuk data yang jawabannya diketahui."""
import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

a = np.random.default_rng(7)
bulat = make_blobs(1200, centers=[(0, 0), (6, 0), (3, 5)], cluster_std=1.0, random_state=7)
X, y = make_blobs(1200, centers=[(0, 0), (0, 3), (0, 6)], cluster_std=0.6, random_state=7)
lonjong = (X @ np.array([[6, 0], [0, 1]]), y)
bulan = make_moons(1200, noise=0.07, random_state=7)
derau = a.uniform([-1.5, -1], [2.5, 1.5], (200, 2))
bulan_derau = (np.r_[bulan[0], derau], np.r_[bulan[1], np.full(200, -1)])
print("indeks Rand yang disesuaikan, 1 berarti pengelompokan tepat")
print("bentuk                    k-means     GMM   HDBSCAN   dianggap derau")
for nama, (X, y), k in (("bulat", bulat, 3), ("lonjong", lonjong, 3), ("bulan sabit", bulan, 2), ("bulan sabit dan derau", bulan_derau, 2)):
    H = HDBSCAN(min_cluster_size=40, copy=True).fit_predict(X)
    asli = y >= 0
    n = [adjusted_rand_score(y[asli], l[asli]) for l in (KMeans(k, n_init=10, random_state=7).fit_predict(X),
         GaussianMixture(k, n_init=20, init_params="random_from_data", random_state=7).fit_predict(X), H)]
    print(f"{nama:<24} {n[0]:8.3f} {n[1]:7.3f} {n[2]:9.3f} {(H < 0).mean():12.3f}")
g = GaussianMixture(3, n_init=5, random_state=7).fit_predict(lonjong[0])
print(f"\nGMM pada bentuk lonjong, titik awal k-means, 5 percobaan: {adjusted_rand_score(lonjong[1], g):.3f}")

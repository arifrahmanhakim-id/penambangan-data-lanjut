"""K-means dari nol, pengaruh titik awal, klasterisasi hierarkis, dan klaster spektral."""
import time
import numpy as np
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans, MiniBatchKMeans, SpectralClustering
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score as ari

def kmeans(X, k, acak, pintar=False, langkah=100):
    """Mengembalikan label, jumlah kuadrat jarak, dan banyaknya putaran."""
    P = [X[acak.integers(len(X))]]
    while len(P) < k:
        d = np.min([((X - p) ** 2).sum(1) for p in P], 0)
        P.append(X[acak.choice(len(X), p=d / d.sum() if pintar else None)])
    P = np.array(P)
    for i in range(langkah):
        g = ((X[:, None] - P) ** 2).sum(2).argmin(1)
        B = np.array([X[g == j].mean(0) if (g == j).any() else P[j] for j in range(k)])
        if np.allclose(B, P): break
        P = B
    return g, ((X - P[g]) ** 2).sum(), i + 1

X, y = make_blobs(1000, centers=[(a, b) for a in range(0, 15, 5) for b in range(0, 15, 5)], cluster_std=0.8, random_state=7)
print("sembilan klaster bulat, 200 kali percobaan\ntitik awal     jawaban terbaik tercapai   putaran   kuadrat jarak rata-rata / terbaik")
H = {n: [kmeans(X, 9, np.random.default_rng(b), n == "k-means++") for b in range(200)] for n in ("acak", "k-means++")}
terbaik = min(h[1] for L in H.values() for h in L)
for n, L in H.items():
    J = np.array([h[1] for h in L]); print(f"{n:<14} {np.mean(J < terbaik * 1.01):24.2f} {np.mean([h[2] for h in L]):9.1f} {J.mean() / terbaik:27.2f}")

acak = np.random.default_rng(7)
bulat, yb = make_blobs(600, centers=[(0, 0), (6, 0), (3, 5)], random_state=7)
beda = np.r_[acak.normal((0, 0), 2, (500, 2)), acak.normal((9, 0), .4, (50, 2)), acak.normal((9, 4), .4, (50, 2))]; yd = np.repeat([0, 1, 2], (500, 50, 50))
bulan, ym = make_moons(600, noise=0.06, random_state=7)
print("\nindeks Rand yang disesuaikan       bulat   beda ukuran   bulan sabit")
S = ((bulat, yb), (beda, yd), (bulan, ym))
for n in ("single", "complete", "average", "ward"):
    print(f"hierarkis, {n:<20}" + "".join(f"{ari(y, fcluster(linkage(D, n), len(set(y)), 'maxclust')):{w}.3f}" for (D, y), w in zip(S, (9, 14, 14))))
print(f"{'k-means':<31}" + "".join(f"{ari(y, KMeans(len(set(y)), n_init=10, random_state=7).fit_predict(D)):{w}.3f}" for (D, y), w in zip(S, (9, 14, 14))))
print(f"{'spektral, 10 tetangga':<31}" + "".join(f"{ari(y, SpectralClustering(len(set(y)), affinity='nearest_neighbors', n_neighbors=10, random_state=7).fit_predict(D)):{w}.3f}" for (D, y), w in zip(S, (9, 14, 14))))
print("\nkorelasi kofenetik, data bulat: " + ", ".join(f"{n} {cophenet(linkage(bulat, n), pdist(bulat))[0]:.2f}" for n in ("single", "complete", "average", "ward")))

Z, yz = make_blobs(300_000, centers=20, n_features=20, cluster_std=4.0, random_state=7)
print("\n300 ribu baris, 20 kolom, 20 klaster   detik   ARI")
for n, m in (("k-means", KMeans(20, n_init=1, random_state=7)), ("k-means per kelompok 4096 baris", MiniBatchKMeans(20, batch_size=4096, n_init=3, random_state=7))):
    t = time.time(); g = m.fit_predict(Z); print(f"{n:<37} {time.time() - t:6.1f} {ari(yz, g):5.3f}")

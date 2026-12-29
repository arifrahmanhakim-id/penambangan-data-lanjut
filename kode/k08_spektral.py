"""Klasterisasi spektral dari nol, dan kesepakatan banyak klasterisasi pada data mahasiswa"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler
from data_mahasiswa import muat

def spektral(X, k, tetangga=10):
    """Vektor eigen Laplace ternormalisasi, lalu k-means pada barisnya."""
    A = kneighbors_graph(X, tetangga); A = ((A + A.T) > 0).astype(float)
    d = np.asarray(A.sum(1)).ravel() ** -0.5
    L = csr_matrix(A.multiply(d[:, None]).multiply(d[None]))
    nilai, V = eigsh(L, max(k, 8), which="LA", v0=np.ones(len(X)))
    urut = np.argsort(-nilai); V = V[:, urut[:k]]
    V = V / np.linalg.norm(V, axis=1, keepdims=True).clip(1e-12)
    return KMeans(k, n_init=10, random_state=7).fit_predict(V), 1 - nilai[urut]

A = np.array([[0, 1, 1, 0, 0], [1, 0, 1, 0, 0], [1, 1, 0, 1, 0], [0, 0, 1, 0, 1], [0, 0, 0, 1, 0]], float)
D = np.diag(A.sum(1)); nilai, V = np.linalg.eigh(D - A)
print("lima simpul, nilai eigen", nilai.round(3) + 0.0, "\nvektor Fiedler", (V[:, 1] * np.sign(V[4, 1])).round(2))

data = {"dua bulan sabit": (*make_moons(600, noise=.07, random_state=7), 2), "dua lingkaran": (*make_circles(600, noise=.05, factor=.5, random_state=7), 2),
        "tiga gumpalan": (*make_blobs(600, centers=[(0, 0), (4, 0), (2, 3.5)], cluster_std=.9, random_state=7), 3)}
print("\nbentuk              k-means   spektral   lima nilai eigen terkecil")
for nama, (X, t, k) in data.items():
    s, e = spektral(X, k); print(f"{nama:18s} {ari(t, KMeans(k, n_init=10, random_state=7).fit_predict(X)):8.3f} {ari(t, s):10.3f}   ", " ".join(f"{abs(v):.4f}" for v in e[:5]))
X, t, k = data["dua bulan sabit"]
print("\ntetangga pada graf  ", " ".join(f"{q:6d}" for q in (3, 5, 10, 20, 40, 80)))
print("kecocokan           ", " ".join(f"{ari(t, spektral(X, 2, q)[0]):6.3f}" for q in (3, 5, 10, 20, 40, 80)))

F, _, hasil = muat(); Z = StandardScaler().fit_transform(F); a = np.random.default_rng(7); i = a.choice(len(Z), 1500, replace=False); Z = Z[i]
print("\nkesepakatan 100 klasterisasi pada 1.500 mahasiswa")
print("k   pasangan mantap   pasangan ragu   mahasiswa di perbatasan")
for k in (2, 3, 4, 5, 6):
    C, N = np.zeros((1500, 1500), np.float32), np.zeros((1500, 1500), np.float32)
    for r in range(100):
        p = a.choice(1500, 1050, replace=False); g = KMeans(k, n_init=1, random_state=r).fit_predict(Z[p])
        H = np.zeros((1500, k), np.float32); H[p, g] = 1; o = H.sum(1); C += H @ H.T; N += np.outer(o, o)
    R = C / N.clip(1); at = np.triu_indices(1500, 1); r = R[at]; ragu = (r > .1) & (r < .9)
    batas = ((R > .1) & (R < .9)).mean(1) > .5
    print(f"{k} {1 - ragu.mean():17.3f} {ragu.mean():15.3f} {batas.mean():25.3f}")

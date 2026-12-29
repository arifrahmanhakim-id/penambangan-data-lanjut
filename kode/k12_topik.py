"""Model topik LDA dengan pengundian Gibbs dari nol, dan ukuran keterpaduan topiknya"""
from collections import Counter
import numpy as np
from numba import njit
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from korpus import artikel, pecah

@njit
def undi(dok, kata, z, K, V, D, alfa, beta, putaran, benih):
    """Gibbs yang disatukan: setiap kata memilih ulang topiknya."""
    np.random.seed(benih); nd, nk, n = np.zeros((D, K)), np.zeros((K, V)), np.zeros(K); p = np.zeros(K)
    for i in range(len(z)): nd[dok[i], z[i]] += 1; nk[z[i], kata[i]] += 1; n[z[i]] += 1
    for _ in range(putaran):
        for i in range(len(z)):
            d, v, k = dok[i], kata[i], z[i]
            nd[d, k] -= 1; nk[k, v] -= 1; n[k] -= 1; t = 0.0
            for q in range(K):
                t += (nd[d, q] + alfa) * (nk[q, v] + beta) / (n[q] + V * beta)
                p[q] = t
            u = np.random.random() * t; k = 0
            while p[k] < u: k += 1
            z[i] = k; nd[d, k] += 1; nk[k, v] += 1; n[k] += 1
    return nd, nk

d = artikel(3000); buang = set(StopWordRemoverFactory().get_stop_words()) | set("adalah yang dari pada dengan untuk ini itu oleh sebagai dalam tidak ke di dan juga atau merupakan memiliki tahun menjadi lebih sebuah para salah satu bagian akan karena seperti antara secara beberapa the of and in".split())
T = [[k for k in pecah(t[:4000]) if len(k) > 3 and k not in buang] for t in d["text"]]
df = Counter(k for t in T for k in set(t)); kamus = sorted(k for k, c in df.items() if 20 <= c <= 600); no = {k: i for i, k in enumerate(kamus)}
dok = np.array([i for i, t in enumerate(T) for k in t if k in no]); kata = np.array([no[k] for t in T for k in t if k in no]); D, V = len(T), len(kamus)
print(f"artikel {D}, kata berbeda {V}, kemunculan {len(kata)}")
B = np.zeros((D, V), np.float32); B[dok, kata] = 1
def terpadu(kata10):
    """NPMI rata-rata pasangan sepuluh kata teratas."""
    A = B[:, kata10]; C = A.T @ A / D; p = np.diag(C); i, j = np.triu_indices(len(kata10), 1); c = np.maximum(C[i, j], 1e-12)
    return np.mean(np.log(c / (p[i] * p[j])) / -np.log(c))
a = np.random.default_rng(7); print("\ntopik   keterpaduan rata-rata   topik terburuk   kata teratas yang berbeda"); simpan = {}
for K in (5, 10, 20, 40):
    nd, nk = undi(dok, kata, a.integers(K, size=len(kata)), K, V, D, .1, .01, 200, 7); atas = np.argsort(-nk, 1)[:, :10]; h = np.array([terpadu(x) for x in atas]); simpan[K] = nd, nk, atas, h
    print(f"{K:5d} {h.mean():23.3f} {h.min():16.3f} {len(set(atas.ravel())) / atas.size:27.2f}")
print(f"sepuluh kata acak {np.mean([terpadu(a.choice(V, 10, replace=False)) for _ in range(200)]):11.3f}")
nd, nk, atas, h = simpan[20]; print("\ncontoh topik dari 20")
for k in [*np.argsort(-h)[:5], *np.argsort(h)[:2]]: print(f"{h[k]:6.3f} {nk[k].sum() / nk.sum():5.1%}  " + " ".join(kamus[v] for v in atas[k][:7]))
P = (nd + .1) / (nd + .1).sum(1, keepdims=True); i = int(np.argmin(np.abs(P.max(1) - .5))); u = np.argsort(-P[i])[:3]
print("\nartikel campuran:", d["title"][i], "|", "; ".join(f"{P[i, k]:.2f} {' '.join(kamus[v] for v in atas[k][:3])}" for k in u))
nd2, nk2 = undi(dok, kata, a.integers(20, size=len(kata)), 20, V, D, .1, .01, 200, 8); F, G = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (nk, nk2)); c = (F @ G.T).max(1)
print(f"topik yang ditemukan lagi dengan undian lain (kemiripan di atas 0,8) {(c > .8).sum()} dari 20")

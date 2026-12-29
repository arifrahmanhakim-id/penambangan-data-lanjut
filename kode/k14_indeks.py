"""Mempercepat pencarian vektor: kelompok terdekat (IVF) dan vektor yang dipadatkan (PQ)."""
import time
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from k14_cari import SOAL, V, nomor, teks
from bahasa import vektor
d = np.load("../data/vektor_skipgram.npz"); X = d["vektor"].astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True); n, D = X.shape
a = np.random.default_rng(7); q = a.choice(n, 500, replace=False); benar = np.array([np.argsort(-(X @ X[i]))[:11] for i in q])
def kena(cari): t = time.perf_counter(); h = [cari(i) for i in q]; t = (time.perf_counter() - t) / len(q) * 1000; return np.mean([len(set(h[k]) & set(benar[k])) / 11 for k in range(len(q))]), t
def teratas(s, k=11): i = np.argpartition(-s, min(k, len(s) - 1))[:k]; return i
r, t = kena(lambda i: teratas(X @ X[i])); print(f"vektor {n}, panjang {D}, {X.nbytes / 1e6:.0f} MB\n\ncara                         diperiksa   sebelas teratas ditemukan   milidetik\nsemua vektor {1:25.3f} {r:23.3f} {t:15.2f}")
K = 256; km = MiniBatchKMeans(K, n_init=3, batch_size=4096, random_state=7).fit(X); P = km.cluster_centers_; isi = [np.flatnonzero(km.labels_ == k) for k in range(K)]; Xk = [X[i] for i in isi]
for buka in (1, 4, 16, 64):
    lihat = []
    def cari(i):
        g = np.argpartition(-(P @ X[i]), buka)[:buka]; s = np.concatenate([Xk[k] @ X[i] for k in g]); j = np.concatenate([isi[k] for k in g]); lihat.append(len(j)); return j[teratas(s)]
    r, t = kena(cari); print(f"{K} kelompok, buka {buka:<8} {np.mean(lihat) / n:9.3f} {r:23.3f} {t:15.2f}")
B = 20; L = D // B; sandi = [MiniBatchKMeans(256, n_init=1, batch_size=4096, random_state=7).fit(X[:, k * L:(k + 1) * L]) for k in range(B)]; C = np.stack([s.labels_ for s in sandi], 1).astype(np.uint8)
def padat(i, ulang=0):
    s = np.zeros(n, np.float32)
    for k in range(B): s += (sandi[k].cluster_centers_ @ X[i, k * L:(k + 1) * L]).astype(np.float32)[C[:, k]]
    if not ulang: return teratas(s)
    j = teratas(s, ulang); return j[teratas(X[j] @ X[i])]
print(f"\nvektor dipadatkan menjadi {B} bita, seluruhnya {C.nbytes / 1e6:.1f} MB")
for nama, u in (("hanya vektor padat", 0), ("100 teratas dihitung ulang", 100)): r, t = kena(lambda i: padat(i, u)); print(f"{nama:<28} ditemukan {r:.3f}")
Q = vektor([s[0] for s in SOAL]); pasal = np.array([s[1] for s in SOAL]); print("\npenggalan (kata)   banyak   urutan 1   tiga teratas")
for p, g in ((20, 15), (40, 30), (60, 45), (120, 90), (9999, 9999)):
    T = [(i, " ".join(t.split()[j:j + p])) for i, t in enumerate(teks) for j in range(0, max(1, len(t.split()) - (p - g)), g)]; W, asal = (vektor([t for _, t in T], "passage: "), np.array([i for i, _ in T])) if p < 9999 else (V, np.arange(len(teks)))
    S = np.stack([(Q @ W[asal == i].T).max(1) for i in range(len(teks))], 1); r = np.array([1 + (S[k] > S[k, np.flatnonzero(nomor == pasal[k])[0]]).sum() for k in range(len(Q))]); print(f"{p if p < 9999 else 'pasal utuh':<16} {len(W):8d} {(r == 1).mean():10.3f} {(r <= 3).mean():14.3f}", flush=True)

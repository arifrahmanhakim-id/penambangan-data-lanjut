"""BPR, keragaman daftar, dan barang baru."""
import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from k18_rekomendasi import K, d, kode, nilai, siap

X, Y, n, laris, S = siap(pl.datetime(2011, 9, 9), pl.datetime(2011, 12, 10)); punya = (X[:n] > 0).toarray(); a = np.random.default_rng(7)
nama = dict(d.group_by("kode").agg(pl.col("nama").mode().min()).iter_rows()); V = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit_transform([nama[k] for k in kode]); M = (V @ V.T).toarray(); np.fill_diagonal(M, 0)
B = (X > 0).astype(float).tocsr(); C = B.tocoo()
def bpr(faktor=48, putaran=30, laju=.05, lam=.01, kelompok=2048):
    """Barang yang dibeli harus berskor lebih tinggi daripada barang undian."""
    U, W = a.normal(0, .05, (X.shape[0], faktor)), a.normal(0, .05, (X.shape[1], faktor)); b = np.zeros(X.shape[1]); rapat = B.toarray() > 0
    for _ in range(putaran):
        o = a.permutation(C.nnz)
        for k in range(0, len(o), kelompok):
            u, i = C.row[o[k:k + kelompok]], C.col[o[k:k + kelompok]]; j = a.integers(0, X.shape[1], len(u)); s = ~rapat[u, j]; u, i, j = u[s], i[s], j[s]
            g = 1 / (1 + np.exp(np.clip((U[u] * (W[i] - W[j])).sum(1) + b[i] - b[j], -30, 30)))[:, None]; Uu, Wi, Wj = U[u].copy(), W[i].copy(), W[j].copy()
            np.add.at(U, u, laju * (g * (Wi - Wj) - lam * Uu)); np.add.at(W, i, laju * (g * Uu - lam * Wi)); np.add.at(W, j, laju * (-g * Uu - lam * Wj)); np.add.at(b, i, laju * g[:, 0]); np.add.at(b, j, -laju * g[:, 0])
    return U[:n] @ W.T + b
S["urutan pasangan (BPR)"] = bpr(); S["kemiripan nama"] = np.asarray((B[:n] @ M))
def mirip(T): return np.mean([M[np.ix_(t, t)].sum() / (K * (K - 1)) for t in T])
print("penyusun saran             NDCG@10   ragam barang   kemiripan di dalam daftar")
for k in ("tetangga barang", "faktorisasi matriks", "urutan pasangan (BPR)", "kemiripan nama"): p, g, h, r, T, m = nilai(S[k], Y, punya); print(f"{k:<24} {g.mean():9.3f} {r:14.3f} {mirip(T[m]):20.3f}")
def mmr(s, lam):
    """Menukar sedikit skor dengan barang yang tidak mirip dengan yang sudah terpilih."""
    H = np.full(s.shape, -np.inf)
    for u in range(n):
        c = np.argsort(-np.where(punya[u], -np.inf, s[u]))[:50]; q = s[u, c] / max(s[u, c[0]], 1e-9); ambil, dekat = [], np.zeros(50)
        for r in range(K): v = lam * q - (1 - lam) * dekat; v[ambil] = -np.inf; t = int(v.argmax()); ambil.append(t); dekat = np.maximum(dekat, M[c[t], c])
        H[u, c[ambil]] = np.arange(K, 0, -1)
    return H
print("\nbobot skor   NDCG@10   kemiripan di dalam daftar")
for lam in (1, .8, .6, .4): p, g, h, r, T, m = nilai(mmr(S["faktorisasi matriks"], lam), Y, punya); print(f"{lam:10.1f} {g.mean():9.3f} {mirip(T[m]):20.3f}")
print("\nbarang uji yang riwayatnya disembunyikan, seolah-olah baru")
baru = a.choice(X.shape[1], 300, replace=False); Z = B.tolil(); Z[:, baru] = 0; Z = Z.tocsr(); G = np.asarray((Z.T @ Z).todense()); np.fill_diagonal(G, 0)
def peringkat(s): return np.mean([(s[u, baru][~Yb] < s[u, baru][Yb][:, None]).mean() + .5 * (s[u, baru][~Yb] == s[u, baru][Yb][:, None]).mean() for u in range(n) if (Yb := (Y[u, baru] & ~punya[u, baru])).any()])
print(f"peluang barang yang dibeli berperingkat di atas yang tidak\ntetangga barang {peringkat(np.asarray(Z[:n] @ G)):.3f}, kemiripan nama {peringkat(np.asarray(Z[:n] @ M)):.3f}")
print("\nNDCG@10 bila barang yang dibeli hanya dibandingkan dengan 100 barang undian")
for k in ("terlaris 90 hari", "tetangga barang", "faktorisasi matriks"):
    s, h = S[k], []
    for u in range(n):
        b = np.flatnonzero(Y[u] & ~punya[u]); c = np.flatnonzero(~Y[u] & ~punya[u])
        if len(b): t = (s[u, a.choice(c, 100, replace=False)] >= s[u, a.choice(b)]).sum(); h.append(1 / np.log2(t + 2) if t < K else 0)
    print(f"{k:<24} {np.mean(h):.3f}")

"""Inti jaringan, kelompok di sekitar satu simpul, dan tetangga yang justru berbeda jenis."""
import networkx as nx
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, diags
from sklearn.metrics import roc_auc_score
from data_github import muat as github
from data_ritel import muat as ritel
from k17_graf import jaringan

G, y = github(); inti = nx.core_number(G); c = np.array([inti[i] for i in range(len(y))]); k = np.array([G.degree(i) for i in range(len(y))])
print("inti ke-   simpul   pembelajaran mesin   derajat terkecil di dalamnya")
for t in (1, 5, 10, 20, c.max()):
    d = np.flatnonzero(c >= t); H = G.subgraph(d); print(f"{t:<10d} {len(d):6d} {y[d].mean():20.3f} {min(x for _, x in H.degree()):20d}")
o = np.argsort(-k)[:100]; print(f"di antara 100 simpul berderajat terbesar, di dalam inti terdalam: {(c[o] == c.max()).sum()}")

d = ritel(); nama = dict(d.group_by("kode").agg(pl.col("nama").mode().min()).iter_rows())
kode = sorted(d["kode"].value_counts().filter(pl.col("count") >= 100)["kode"]); A, C, _ = jaringan(d, kode)
W = csr_matrix(np.where(A, C, 0).astype(float)); m = np.asarray(W.sum(1)).ravel(); P = diags(1 / np.maximum(m, 1)) @ W

def dekat(benih, kembali=0.15, langkah=100):
    """PageRank yang selalu dapat pulang ke simpul benih."""
    e = np.zeros(len(m)); e[benih] = 1; p = e.copy()
    for _ in range(langkah): p = kembali * e + (1 - kembali) * (P.T @ p)
    return p

def kelompok(benih, paling=200):
    """Menambah simpul satu per satu, lalu berhenti pada batas yang paling jarang diseberangi."""
    urut = np.argsort(-dekat(benih) / np.maximum(m, 1))[:paling]; isi = np.zeros(len(m)); dalam = vol = 0; h = []
    for i in urut:
        dalam += 2 * (W[[i]] @ isi)[0]; vol += m[i]; isi[i] = 1; h.append((vol - dalam) / min(vol, m.sum() - vol))
    b = int(np.argmin(h[2:])) + 3
    return urut[:b], h[b - 1]

for cari in ("ALARM CLOCK BAKELIKE RED", "PAPER CHAIN KIT 50'S CHRISTMAS"):
    b = next(i for i, x in enumerate(kode) if nama[x].strip().replace(" ", "") == cari.replace(" ", ""))
    g, h = kelompok(b); print(f"\nbenih {nama[kode[b]].strip()}: {len(g)} barang, konduktansi {h:.2f}")
    for i in g[:5]: print("   ", nama[kode[i]].strip()[:50])

a = np.random.default_rng(7); n = 3000; z = np.repeat([0, 1], n // 2)
def buat(sejenis, derajat=8):
    """Setiap tautan menghubungkan sesama jenis dengan peluang tertentu."""
    i = a.integers(0, n, n * derajat // 2); s = a.random(len(i)) < sejenis
    j = a.integers(0, n // 2, len(i)) + np.where(s, z[i], 1 - z[i]) * (n // 2)
    M = csr_matrix((np.ones(len(i)), (i, j)), (n, n)); M = ((M + M.T) > 0).astype(float); M.setdiag(0); return M
def sebar(M, l, tanda=1.0, alfa=0.85):
    q = np.maximum(np.asarray(M.sum(1)).ravel(), 1); N = diags(q ** -.5) @ M @ diags(q ** -.5)
    Y = np.zeros(n); Y[l] = 2 * z[l] - 1; F = Y.copy()
    for _ in range(30): F = alfa * tanda * (N @ F) + (1 - alfa) * Y
    return F
print("\nROC-AUC dengan 5% simpul berlabel\ntautan sesama jenis   penyebaran biasa   tanda dipelajari")
for h in (0.9, 0.7, 0.5, 0.3, 0.1):
    r = []
    for _ in range(5):
        M = buat(h); l = a.permutation(n)[:150]; u = np.setdiff1d(np.arange(n), l); i, j = M[l][:, l].nonzero()
        taksir = np.mean(z[l][i] == z[l][j]) if len(i) else 0.5
        r.append([roc_auc_score(z[u], sebar(M, l)[u]), roc_auc_score(z[u], sebar(M, l, 1.0 if taksir >= 0.5 else -1.0)[u])])
    print(f"{h:<21} {np.mean(r, 0)[0]:16.3f} {np.mean(r, 0)[1]:18.3f}")

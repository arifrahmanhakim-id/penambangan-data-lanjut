"""Perbandingan enam penyusun saran."""
import numpy as np
import polars as pl
import torch
from lightgbm import LGBMRanker
from scipy.sparse import csr_matrix, diags
from data_ritel import muat

K = 10
d = muat().with_columns(pl.col("waktu").dt.date().alias("hari"))
def bagi(d, uji, akhir):
    """Riwayat sebelum tanggal uji dan barang yang baru pertama kali dibeli sesudahnya."""
    lama, baru = d.filter(pl.col("waktu") < uji), d.filter(pl.col("waktu").is_between(uji, akhir, closed="left"))
    return lama, baru
kode = sorted(d.filter(pl.col("waktu") < pl.datetime(2011, 6, 1))["kode"].value_counts().filter(pl.col("count") >= 20)["kode"])
no = {k: i for i, k in enumerate(kode)}
def matriks(x, orang):
    x = x.filter(pl.col("kode").is_in(kode) & pl.col("pembeli").is_in(list(orang))).group_by("pembeli", "kode").agg(pl.col("nota").n_unique().alias("n"))
    return csr_matrix((x["n"].to_numpy().astype(float), ([orang[p] for p in x["pembeli"]], [no[k] for k in x["kode"]])), (len(orang), len(kode)))

def populer(X, hari90): return np.tile(hari90, (X.shape[0], 1))
def tetangga(X):
    B = (X > 0).astype(float); n = np.asarray(B.sum(0)).ravel()
    S = (diags(1 / np.sqrt(n + 10)) @ (B.T @ B) @ diags(1 / np.sqrt(n + 10))).toarray(); np.fill_diagonal(S, 0)
    return B @ S
def als(X, faktor=48, alpha=10, lam=30, putaran=10, benih=7):
    """Faktorisasi matriks untuk umpan balik implisit."""
    a = np.random.default_rng(benih); C = X.copy(); C.data = alpha * np.log1p(C.data)
    U, V = a.normal(0, 0.05, (X.shape[0], faktor)), a.normal(0, 0.05, (X.shape[1], faktor))
    def perbarui(C, V):
        G, U = V.T @ V + lam * np.eye(faktor), np.zeros((C.shape[0], faktor))
        for i in range(C.shape[0]):
            k = slice(C.indptr[i], C.indptr[i + 1]); v, c = V[C.indices[k]], C.data[k]
            U[i] = np.linalg.solve(G + (v * c[:, None]).T @ v, v.T @ (1 + c))
        return U
    Ct = C.T.tocsr()
    for _ in range(putaran):
        U = perbarui(C, V); V = perbarui(Ct, U)
    return U @ V.T
def siap(uji, akhir):
    lama, baru = bagi(d, uji, akhir)
    orang = {p: i for i, p in enumerate(sorted(set(lama["pembeli"]) & set(baru["pembeli"])))}
    semua = {**orang, **{p: len(orang) + i for i, p in enumerate(sorted(set(lama["pembeli"]) - set(orang)))}}
    X, Y = matriks(lama, semua), (matriks(baru, orang) > 0).toarray()
    akhir90 = matriks(lama.filter(pl.col("waktu") >= uji - pl.duration(days=90)), semua)
    laris = np.asarray((akhir90 > 0).sum(0)).ravel().astype(float)
    n = len(orang)
    return X, Y, n, laris, {"terlaris 90 hari": populer(X[:n], laris), "tetangga barang": tetangga(X)[:n], "faktorisasi matriks": als(X)[:n]}
def nilai(S, Y, punya):
    """Presisi, NDCG, dan ragam barang untuk saran barang yang belum pernah dibeli."""
    S = np.where(punya, -np.inf, S); Y = Y & ~punya; m = Y.any(1)
    T = np.argsort(-S, 1, kind="stable")[:, :K]; kena = np.take_along_axis(Y, T, 1)[m]
    w = 1 / np.log2(np.arange(2, K + 2)); ideal = np.array([w[:min(K, x)].sum() for x in Y[m].sum(1)])
    return kena.mean(), ((kena * w).sum(1) / ideal), kena.any(1).mean(), len(np.unique(T[m])) / S.shape[1], T, m

if __name__ == "__main__":
    t = [pl.datetime(2011, 6, 9), pl.datetime(2011, 9, 9), pl.datetime(2011, 12, 10)]
    X0, Y0, n0, l0, S0 = siap(t[0], t[1])
    X, Y, n, laris, S = siap(t[1], t[2])
    punya0, punya = (X0[:n0] > 0).toarray(), (X[:n] > 0).toarray()
    a = np.random.default_rng(7)
    S["acak"] = a.random(Y.shape)
    def calon(S, punya, laris, X, n):
        """Seratus calon dari tiap penyusun, lalu fitur untuk pemeringkat."""
        ambil = np.zeros_like(punya)
        for s in S: np.put_along_axis(ambil, np.argsort(-np.where(punya, -np.inf, s), 1)[:, :100], True, 1)
        ambil &= ~punya; u, b = np.nonzero(ambil); banyak = np.asarray((X[:n] > 0).sum(1)).ravel()
        pangkat = [np.argsort(np.argsort(-s, 1), 1) for s in S]
        return u, b, np.column_stack([s[u, b] for s in S] + [p[u, b] for p in pangkat] + [banyak[u], np.asarray((X > 0).sum(0)).ravel()[b]])
    tiga = ("terlaris 90 hari", "tetangga barang", "faktorisasi matriks")
    u0, b0, F0 = calon([S0[k] for k in tiga], punya0, l0, X0, n0)
    u, b, F = calon([S[k] for k in tiga], punya, laris, X, n)
    m = LGBMRanker(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=100, random_state=7, n_jobs=4, verbose=-1)
    m.fit(F0, Y0[u0, b0].astype(int), group=np.bincount(u0, minlength=n0)[np.unique(u0)])
    P = np.full(Y.shape, -1e9); P[u, b] = m.predict(F); S["dua tahap"] = P
    print(f"pembeli diuji {n}, barang {len(kode)}, riwayat terisi {(X > 0).mean():.4f}")
    print(f"pembeli dengan pembelian barang baru {(Y & ~punya).any(1).sum()}, tengah {np.median((Y & ~punya).sum(1)):.0f} barang baru\n")
    print("penyusun saran           presisi@10  NDCG@10  dapat 1 atau lebih  ragam barang")
    H = {}
    for k in ("acak", *tiga, "dua tahap"):
        p, g, h, r, T, mm = nilai(S[k], Y, punya); H[k] = g
        print(f"{k:<24} {p:10.3f} {g.mean():8.3f} {h:19.3f} {r:13.3f}")
    beda = H["dua tahap"] - H["tetangga barang"]; b_ = [a.choice(beda, len(beda)).mean() for _ in range(2000)]
    print(f"selisih NDCG dua tahap terhadap tetangga barang {beda.mean():.4f}, selang 95% [{np.quantile(b_, .025):.4f}; {np.quantile(b_, .975):.4f}]")
    banyak = np.asarray((X[:n] > 0).sum(1)).ravel()[mm]
    print("\nNDCG@10 menurut banyaknya barang dalam riwayat")
    print("riwayat        pembeli  terlaris  tetangga  faktorisasi  dua tahap")
    for lo, hi in ((1, 10), (10, 30), (30, 100), (100, 9999)):
        q = (banyak >= lo) & (banyak < hi)
        print(f"{(f'{lo} sampai {hi - 1}' if hi < 9999 else f'{lo} atau lebih'):<14} {q.sum():7d} {H[tiga[0]][q].mean():9.3f} {H[tiga[1]][q].mean():9.3f} {H[tiga[2]][q].mean():12.3f} {H['dua tahap'][q].mean():10.3f}")
    ulang = np.where(punya, X[:n].toarray(), 0); T = np.argsort(-ulang, 1, kind="stable")[:, :K]
    kena = np.take_along_axis(Y, T, 1); print(f"\nbila barang lama boleh disarankan, mengulang barang tersering memberi presisi {kena.mean():.3f}")
    acak_uji = a.random(Y.shape)
    # pembagian acak, sebagai pembanding cara menilai yang keliru
    lama = d.filter(pl.col("waktu") < t[2]).filter(pl.col("kode").is_in(kode)).select("pembeli", "kode").unique()
    q = a.random(lama.height) < 0.2; o = {p: i for i, p in enumerate(sorted(set(lama["pembeli"])))}
    baris = np.array([o[p] for p in lama["pembeli"]]); lajur = np.array([no[k] for k in lama["kode"]])
    R = csr_matrix((np.ones((~q).sum()), (baris[~q], lajur[~q])), (len(o), len(kode))); Q = np.zeros(R.shape, bool); Q[baris[q], lajur[q]] = True
    print(f"tetangga barang bila data uji diambil acak: NDCG@10 {nilai(tetangga(R), Q, (R > 0).toarray())[1].mean():.3f}")

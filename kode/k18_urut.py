"""Menebak keranjang berikutnya dari kebiasaan sendiri, waktu, dan keranjang terakhir"""
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, diags
from data_ritel import muat

d = muat().with_columns(hari=pl.col("waktu").dt.date()); laris = d["kode"].value_counts(sort=True).filter(pl.col("count") >= 50)["kode"].to_list(); no = {k: i for i, k in enumerate(laris)}; m = len(laris)
B = d.filter(pl.col("kode").is_in(laris)).group_by("pembeli", "hari", maintain_order=True).agg(pl.col("kode").unique(maintain_order=True)).sort("pembeli", "hari"); H = {}
for p, h, k in B.iter_rows(): H.setdefault(p, []).append((h, [no[x] for x in k]))
H = {p: v for p, v in H.items() if len(v) >= 4}; P = sorted(H); a = np.random.default_rng(7); print(f"pembeli dengan empat kunjungan atau lebih {len(P)}, barang {m}, isi keranjang tengah {np.median([len(k) for v in H.values() for _, k in v]):.0f}")
def matriks(isi): r = [i for i, k in enumerate(isi) for _ in k]; return csr_matrix((np.concatenate([np.ones(len(k)) for k in isi]), (r, np.concatenate(isi).astype(int))), (len(isi), m))
def riwayat(potong, luruh):
    """Hitungan pembelian sendiri; kunjungan lama diberi bobot lebih kecil."""
    r, c, w = [], [], []
    for i, p in enumerate(P):
        v = H[p][:-potong]
        for h, k in v: r += [i] * len(k); c += k; w += [.5 ** ((v[-1][0] - h).days / luruh) if luruh else 1.] * len(k)
    return csr_matrix((w, (r, c)), (len(P), m))
def pindah(potong):
    """Peluang barang b dibeli pada kunjungan sesudah barang a."""
    A, Z = [], []
    for p in P:
        v = H[p][:-potong]
        A += [k for _, k in v[:-1]]; Z += [k for _, k in v[1:]]
    A, Z = matriks(A), matriks(Z); n = np.asarray(A.sum(0)).ravel()
    s = np.asarray(Z.sum(0)).ravel() / A.shape[0]
    mentah = (diags(1 / (n + 20)) @ (A.T @ Z)).toarray()
    return mentah + (20 / (n + 20))[:, None] * s
def calon(potong):
    F, D = riwayat(potong, None), {h: riwayat(potong, h) for h in (30, 90, 180)}; akhir = matriks([H[p][-potong - 1][1] for p in P]); T = pindah(potong); umum = np.asarray((F > 0).sum(0)).ravel() / len(P); G = lambda x: (diags(1 / np.asarray(x.max(1).todense()).ravel()) @ x).toarray()
    U = np.asarray(diags(1 / np.asarray(akhir.sum(1)).ravel()) @ akhir @ T); return {"terlaris": np.tile(umum, (len(P), 1)), "paling sering dibeli sendiri": G(F) + 1e-3 * umum, **{f"sering, paruh waktu {h} hari": G(x) + 1e-3 * umum for h, x in D.items()}, "rantai dari kunjungan terakhir": U}
def nilai(S, potong, k=10):
    T = np.argpartition(-S, k, 1)[:, :k]; Y = [set(H[p][-potong][1]) for p in P]; return np.array([len(set(t) & y) / min(k, len(y)) for t, y in zip(T.tolist(), Y)])
V, U = calon(2), calon(1); g = {w: nilai(V["sering, paruh waktu 180 hari"] + w * V["rantai dari kunjungan terakhir"] / V["rantai dari kunjungan terakhir"].max(1, keepdims=True), 2).mean() for w in (0, .1, .25, .5, 1, 2)}; w = max(g, key=g.get); print("bobot rantai pada kunjungan sebelum terakhir " + ", ".join(f"{x} {v:.4f}" for x, v in g.items()))
U["gabungan sering dan rantai"] = U["sering, paruh waktu 180 hari"] + w * U["rantai dari kunjungan terakhir"] / U["rantai dari kunjungan terakhir"].max(1, keepdims=True); N = {k: nilai(s, 1) for k, s in U.items()}; ada = (riwayat(1, None) > 0).toarray(); lama = np.array([np.mean([ada[i, b] for b in H[p][-1][1]]) for i, p in enumerate(P)]); print(f"bagian keranjang terakhir yang pernah dibeli sebelumnya {lama.mean():.3f}\n\nsepuluh saran untuk kunjungan berikutnya, juga menurut banyaknya kunjungan sebelumnya\npenyusun saran                    recall            3-5   6-15              16+         barang lama")
n = np.array([len(H[p]) - 1 for p in P])
for k, x in N.items(): T = np.argpartition(-U[k], 10, 1)[:, :10]; print(f"{k:32s} {x.mean():7.4f} {x[n <= 5].mean():13.4f} {x[(n > 5) & (n <= 15)].mean():6.4f} {x[n > 15].mean():15.4f} {np.take_along_axis(ada, T, 1).mean():19.3f}")
q = N["gabungan sering dan rantai"] - N["paling sering dibeli sendiri"]; b = q[a.integers(len(q), size=(5000, len(q)))].mean(1); print(f"\ngabungan dikurangi hitungan sendiri {q.mean():+.4f}, selang 95% [{np.quantile(b, .025):+.4f}; {np.quantile(b, .975):+.4f}]")

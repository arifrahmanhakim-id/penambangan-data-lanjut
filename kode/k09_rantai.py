"""Rantai Markov untuk keadaan pembeli dari bulan ke bulan, beserta uji ingatannya"""
import numpy as np
import polars as pl
from scipy.stats import chi2
from data_ritel import muat

d = muat().with_columns(b=(pl.col("waktu").dt.year() - 2009) * 12 + pl.col("waktu").dt.month() - 12)
B = 24; d = d.filter(pl.col("b") < B)                     # Desember 2009 sampai November 2011
n = d.group_by("pembeli", "b").agg(pl.col("nilai").sum())
nomor = {p: i for i, p in enumerate(sorted(n["pembeli"].unique()))}; V = np.zeros((len(nomor), B))
for p, b, v in n.iter_rows(): V[nomor[p], b] = v
mulai = (V > 0).argmax(1); NAMA = ["aktif", "jeda 1-2 bulan", "jeda 3-5 bulan", "jeda 6+ bulan"]
K = np.full(V.shape, -1)
for i in range(len(V)):
    sejak = 0
    for t in range(mulai[i], B):
        sejak = 0 if V[i, t] > 0 else sejak + 1; K[i, t] = 0 if sejak == 0 else 1 if sejak <= 2 else 2 if sejak <= 5 else 3
def hitung(awal, akhir):
    M = np.zeros((4, 4))
    for t in range(awal, akhir):
        ada = K[:, t] >= 0; np.add.at(M, (K[ada, t], K[ada, t + 1]), 1)
    return M
M = hitung(0, 17); P = M / M.sum(1, keepdims=True)
print(f"pembeli {len(V)}, perpindahan pada 18 bulan pertama {M.sum():.0f}")
print(f"\n{'dari / ke':16s}", " ".join(f"{x:>15s}" for x in NAMA))
for x, r in zip(NAMA, P): print(f"{x:16s}", " ".join(f"{v:15.3f}" for v in r))
w, U = np.linalg.eig(P.T); s = np.real(U[:, np.argmax(np.real(w))]); s /= s.sum()
print("sebaran jangka panjang", " ".join(f"{v:.3f}" for v in s), " nilai eigen kedua", f"{sorted(np.abs(w))[-2]:.3f}")
z = np.bincount(K[K[:, 17] >= 0, 17], minlength=4); q = z / z.sum(); print("\nramalan bagian aktif di antara pembeli yang sudah ada pada bulan ke-18")
kini = K[:, 17] >= 0; print("bulan ke depan   rantai   nyata")
for h in range(1, 7): q = q @ P; print(f"{h:14d} {q[0]:8.3f} {(K[kini, 17 + h] == 0).mean():7.3f}")

# apakah keadaan bulan lalu cukup, atau dua bulan lalu masih memberi keterangan
T = np.zeros((4, 4, 4))
for t in range(1, 17):
    ada = K[:, t - 1] >= 0; np.add.at(T, (K[ada, t - 1], K[ada, t], K[ada, t + 1]), 1)
E = T.sum(2, keepdims=True) * T.sum(0) / T.sum((0, 2))[:, None]; ok = T > 0
G = 2 * (T[ok] * np.log(T[ok] / E[ok])).sum(); bebas = sum(((T[:, j].sum(1) > 0).sum() - 1) * ((T[:, j].sum(0) > 0).sum() - 1) for j in range(4))
print(f"\nuji ingatan satu bulan G = {G:.0f}, derajat bebas {bebas}, batas 1% {chi2.ppf(.99, bebas):.0f}")
print("peluang aktif bulan depan menurut dua bulan terakhir")
for i, j, x in ((0, 0, "aktif, aktif"), (1, 0, "jeda pendek, aktif"), (3, 0, "jeda panjang, aktif"), (0, 1, "aktif, jeda"), (1, 1, "jeda, jeda")): print(f"{x:22s} {T[i, j, 0] / T[i, j].sum():.3f}  dari {T[i, j].sum():.0f}")
r = V[:, :18][K[:, :18] == 0].mean(); g = .99; nilai = np.linalg.solve(np.eye(4) - g * P, np.array([r, 0, 0, 0]))
print(f"\nbelanja rata-rata pada bulan aktif {r:.0f} pound; nilai masa depan dengan potongan 1% per bulan")
print("  ".join(f"{x} {v:,.0f}" for x, v in zip(NAMA, nilai)))

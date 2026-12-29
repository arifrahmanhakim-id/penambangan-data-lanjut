"""Kontrol sintetis: menyusun tiruan sebuah stasiun dari stasiun lain untuk menaksir dampak kebijakan"""
from datetime import datetime
import numpy as np
import polars as pl
from scipy.optimize import nnls
from data_udara import DATA

d = pl.read_parquet(DATA / "udara_bersih.parquet").sort("waktu").group_by_dynamic("waktu", every="1w", group_by="station").agg(pl.col("PM2.5").mean()).pivot("station", index="waktu", values="PM2.5").sort("waktu").drop_nulls()
Y = np.log(d.drop("waktu").to_numpy()); nama = d.columns[1:]; mulai = int((d["waktu"] < datetime(2016, 3, 1)).sum()); T = len(Y); print(f"minggu {T}, sebelum kebijakan {mulai}, stasiun {len(nama)}")
def bobot(X, y, berat=1e3):
    """Kuadrat terkecil dengan bobot tak negatif yang berjumlah satu."""
    return nnls(np.vstack([X, berat * np.ones(X.shape[1])]), np.r_[y, berat])[0]
w = bobot(np.array([[1, 3], [2, 5], [3, 4.]]), np.array([2, 3.5, 3.5])); print("contoh kecil, bobot", w.round(2))
def taksir(Y, j):
    lain = [k for k in range(Y.shape[1]) if k != j]; X = Y[:, lain]; geser = Y[:mulai, j].mean() - X[:mulai].mean(0); w = bobot(X[:mulai] + geser, Y[:mulai, j]); beda = Y[:, j] - (X + geser) @ w
    return dict(zip([nama[k] for k in lain], w)), beda
DAMPAK = np.log(.85); j = nama.index("Dongsi"); Z = Y.copy(); Z[mulai:, j] += DAMPAK; w, beda = taksir(Z, j); r = lambda b: np.sqrt(np.mean(b ** 2)); persen = lambda x: 100 * (np.exp(x) - 1)
print("\nkebijakan buatan menurunkan PM2.5 di Dongsi 15% sejak Maret 2016\nstasiun penyusun tiruan: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(w.items(), key=lambda x: -x[1]) if v > .005))
print(f"galat tiruan sebelum kebijakan {r(beda[:mulai]):.3f} (skala log), sesudahnya {r(beda[mulai:]):.3f}"); lain = [k for k in range(len(nama)) if k != j]; m = Z[:, lain].mean(1); did = (Z[mulai:, j].mean() - Z[:mulai, j].mean()) - (m[mulai:].mean() - m[:mulai].mean())
print("\ncara menaksir                      dampak"); print(f"sesudah dikurangi sebelum         {persen(Z[mulai:, j].mean() - Z[:mulai, j].mean()):6.1f}%\nselisih dari selisih              {persen(did):6.1f}%\nkontrol sintetis                  {persen(beda[mulai:].mean()):6.1f}%")
print("\nuji plasebo, kebijakan diandaikan terjadi di stasiun lain\nstasiun          dampak semu   galat sesudah/sebelum"); H = []
for k in range(len(nama)): b = beda if k == j else taksir(Y, k)[1]; H.append((r(b[mulai:]) / r(b[:mulai]), persen(b[mulai:].mean()), nama[k]))
for x, e, n in sorted(H, reverse=True): print(f"{n:16s} {e:+10.1f}% {x:19.2f}")
print(f"nilai p {np.mean([h[0] >= H[j][0] for h in H]):.3f}"); print("\nbila kebijakan diterapkan bergantian di setiap stasiun\ndampak sebenarnya   taksiran rata-rata   simpangan   stasiun berurutan pertama")
for e in (0, -5, -10, -15, -25):
    V, U = [], []
    for k in range(len(nama)): Z = Y.copy(); Z[mulai:, k] += np.log(1 + e / 100); R = [taksir(Z, i)[1] if i == k else None for i in range(len(nama))]; b = R[k]; V.append(persen(b[mulai:].mean())); s = r(b[mulai:]) / r(b[:mulai]); U.append(all(s > h[0] for i, h in enumerate(H) if i not in (k, j)))
    print(f"{e:16d}% {np.mean(V):19.1f}% {np.std(V):10.1f} {np.mean(U):27.2f}")

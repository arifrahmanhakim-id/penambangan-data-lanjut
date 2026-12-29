"""Meninjau aplikasi: ketepatan per musim dan stasiun, kepekaan terhadap biaya, dan nilai setiap bagian."""
import numpy as np
import polars as pl
from k24_sistem import AMBANG, RUMAH
r = pl.read_parquet(RUMAH / "ramalan.parquet").filter(pl.col("n_jawab") >= 8); y, p, akhir = (r["jawab"] > AMBANG).to_numpy(), r["peluang"].to_numpy(), (r["akhir"] > AMBANG).fill_null(False).to_numpy()
rugi = lambda k, y, c=4: 100 * ((k & ~y).mean() + c * (~k & y).mean()); b = r["untuk"].dt.month().to_numpy()
print("musim            hari buruk   tertangkap   aplikasi   nilai terakhir   selalu")
for n, m in (("semi, 3-5", (3, 4, 5)), ("panas, 6-8", (6, 7, 8)), ("gugur, 9-11", (9, 10, 11)), ("dingin, 12-2", (12, 1, 2))): i = np.isin(b, m); print(f"{n:<16} {y[i].mean():10.3f} {(p[i] > .2)[y[i]].mean():12.3f} {rugi(p[i] > .2, y[i]):10.1f} {rugi(akhir[i], y[i]):16.1f} {rugi(y[i] | True, y[i]):8.1f}")
s = r["station"].to_numpy(); H = sorted((rugi(p[s == k] > .2, y[s == k]), rugi(akhir[s == k], y[s == k]), k) for k in set(s)); print(f"\nstasiun dengan kerugian terkecil {H[0][2]} {H[0][0]:.1f}, terbesar {H[-1][2]} {H[-1][0]:.1f}\naplikasi lebih baik di {sum(a < b for a, b, _ in H)} dari {len(H)} stasiun")
print("\nluput dianggap   ambang   diperingati   aplikasi   nilai terakhir   selalu   tidak pernah")
for c in (1, 2, 4, 8, 16): t = 1 / (1 + c); print(f"{c:9d} kali {t:10.2f} {(p > t).mean():13.3f} {rugi(p > t, y, c):10.1f} {rugi(akhir, y, c):16.1f} {rugi(y | True, y, c):8.1f} {rugi(y & False, y, c):14.1f}")
hari = r["untuk"].to_numpy(); u, k = np.unique(hari, return_inverse=True); a = np.random.default_rng(7); d = (p > .2) & ~y, 4 * (~(p > .2) & y), akhir & ~y, 4 * (~akhir & y); D = np.bincount(k, d[0] + d[1] - d[2] - d[3].astype(float)); N = np.bincount(k); w = [a.integers(0, len(u) // 7, len(u) // 7) for _ in range(2000)]
Dm, Nm = (np.add.reduceat(v[:len(u) // 7 * 7], np.arange(0, len(u) // 7 * 7, 7)) for v in (D, N)); h = [100 * Dm[i].sum() / Nm[i].sum() for i in w]; print(f"\nselisih terhadap nilai terakhir {100 * D.sum() / N.sum():.1f}, selang 95% [{np.quantile(h, .025):.1f}; {np.quantile(h, .975):.1f}] (undian per minggu)")

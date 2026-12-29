"""Jarak Mahalanobis, penyimpangan yang disuntikkan, dan keadaan normal yang ikut bergeser."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from data_kompresor import bagi

a = np.random.default_rng(7); C = np.array([[1, .9], [.9, 1]]); X = a.multivariate_normal([0, 0], C, 500); T = np.array([[2, 2], [1.5, -1.5]])
print("titik          skor z terbesar   Mahalanobis\n" + "\n".join(f"({t[0]:.1f}; {t[1]:.1f}) {np.abs(t).max():17.2f} {np.sqrt(t @ np.linalg.inv(C) @ t):13.2f}" for t in T))
w, X, label, latih, batas, uji, nama = bagi(); nama = list(nama); r, s = X[latih].mean(0), X[latih].std(0) + 1e-6; Z = ((X - r) / s).clip(-20, 20)
pca = PCA(0.9).fit(Z[latih]); hutan = IsolationForest(n_estimators=200, random_state=7, n_jobs=2).fit(Z[latih]); I = np.linalg.pinv(np.cov(Z[latih].T) + 1e-3 * np.eye(Z.shape[1])); m = Z[latih].mean(0)
D = {"skor z terbesar": lambda Z: np.abs(Z).max(1), "PCA, galat susun ulang": lambda Z: ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).mean(1),
     "Isolation Forest": lambda Z: -hutan.score_samples(Z), "Mahalanobis": lambda Z: np.sqrt(np.einsum("ij,jk,ik->i", Z - m, I, Z - m))}
i = np.flatnonzero(batas); a.shuffle(i); q, u = i[:len(i) // 2], i[len(i) // 2:]
print("\npenyimpangan disuntikkan pada arus motor, ambang meloloskan 1% keadaan normal\npendeteksi                  0 sb   1 sb   2 sb   4 sb")
j = nama.index("Motor_current")
for n, f in D.items():
    b = np.quantile(f(Z[q]), .99); h = []
    for g in (0, 1, 2, 4): Y = Z[u].copy(); Y[:, j] += g; h.append((f(Y) > b).mean())
    print(f"{n:<25}" + "".join(f"{x:7.2f}" for x in h))
# Rata-rata acuan diperbarui dari 14 hari terakhir, tanpa jendela yang sudah ditandai
hari = w.astype("datetime64[D]"); awal = Z[latih | batas]; f = D["PCA, galat susun ulang"]; b = np.quantile(f(Z[batas]), .995); minggu = (uji & (label == 0)).sum() / 2016
def bergulir(panjang=14):
    tanda = f(Z) > b; G = Z.copy()
    for h in np.unique(hari[uji]):
        lalu = (hari < h) & (hari >= h - np.timedelta64(panjang, "D")) & ~tanda; k = hari == h
        if lalu.sum() > 500: G[k] = (Z[k] - np.median(Z[lalu], 0) + np.median(Z[latih], 0)).clip(-20, 20); tanda[k] = f(G[k]) > b
    return tanda
print("\nacuan normal          jendela palsu/minggu   gangguan   bagian tertangkap")
for n, t in (("tetap sejak Februari", f(Z) > b), ("bergulir 14 hari", bergulir()), ("bergulir 28 hari", bergulir(28))):
    print(f"{n:<22} {(t & uji & (label == 0)).sum() / minggu:19.1f} {sum(t[label == g].any() for g in range(1, 5)):10d} {t[label > 0].mean():19.3f}")
palsu = (f(Z) > b) & uji & (label == 0); h, c = np.unique(hari[palsu], return_counts=True); o = np.argsort(-c)
print(f"\nhari yang memuat alarm palsu {len(h)} dari {len(np.unique(hari[uji]))}\nsepuluh hari terbanyak memuat bagian {c[o[:10]].sum() / c.sum():.2f}, dua hari teratas {', '.join(str(x) for x in h[o[:2]])}")
print("rata-rata                 saat alarm palsu   masa latih")
for n in ("Motor_current", "TP2", "MPG", "DV_pressure", "Oil_temperature"): print(f"{n:<25} {X[palsu, nama.index(n)].mean():16.2f} {X[latih, nama.index(n)].mean():12.2f}")

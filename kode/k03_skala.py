"""Penyamaan skala, sensor yang rusak, golongan nilai, jarak pada dimensi tinggi, dan pengurangan baris."""
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, MinMaxScaler, OneHotEncoder, QuantileTransformer, RobustScaler, StandardScaler
from data_udara import DATA
import polars as pl

a = np.random.default_rng(7); K = ["TEMP", "PRES", "DEWP", "WSPM", "NO2", "CO"]
d = pl.read_parquet(DATA / "udara_bersih.parquet").filter(pl.col("station") == "Dongsi").select("waktu", "O3", *K).drop_nulls().sort("waktu"); X, y = d.select(K).to_numpy(), d["O3"].to_numpy(); n = int(len(y) * .75); L, U, l, u = X[:n], X[n:], y[:n], y[n:]
print("kolom    rata-rata   simpangan"); [print(f"{k:<6} {v.mean():11.1f} {v.std():11.1f}") for k, v in zip(K, L.T)]
R = L.copy(); i = a.random(len(R)) < .005; R[i, 0] = 999                       # sensor suhu mengirim kode galat
C = {"tanpa penyamaan": FunctionTransformer(), "rata-rata dan simpangan baku": StandardScaler(), "terkecil dan terbesar": MinMaxScaler(), "median dan kuartil": RobustScaler(), "peringkat": QuantileTransformer(random_state=7)}
print("\n25 tetangga terdekat, R2 data uji     latih bersih   0,5% suhu bernilai 999")
for k, s in C.items(): f = lambda Z: make_pipeline(s, KNeighborsRegressor(25, n_jobs=2)).fit(Z, l).score(U, u); print(f"{k:<37} {f(L):12.3f} {f(R):18.3f}")
print("\nregresi linear dari satu kolom suhu, R2 data uji"); T, V = L[:, :1], U[:, :1]
print(f"nilai suhu apa adanya             {LinearRegression().fit(T, l).score(V, u):.3f}")
for g in (3, 10, 100, 1000): m = make_pipeline(KBinsDiscretizer(g, encode="onehot", strategy="quantile", quantile_method="averaged_inverted_cdf"), LinearRegression()).fit(T, l); print(f"suhu dalam {len(m[0].bin_edges_[0]) - 1:4d} golongan          {m.score(V, u):.3f}")
print("\nbanyak kolom   jarak terdekat dibagi jarak terjauh")
for p in (1, 2, 10, 100, 1000): Z = a.random((2000, p)); j = np.array([np.sqrt(((Z - q) ** 2).sum(1)) for q in a.random((50, p))]); print(f"{p:12d} {(j.min(1) / j.max(1)).mean():20.3f}")
s = StandardScaler().fit(L); A, B = s.transform(L), s.transform(U); print("\nbaris disimpan   diundi   pusat kelompok")
for m in (100, 500, 2000, n):
    h = [KNeighborsRegressor(5).fit(A[q], l[q]).score(B, u) for q in (a.choice(n, m, replace=False) for _ in range(5 if m < n else 1))]
    if m < n: k = MiniBatchKMeans(m, n_init=1, batch_size=4096, random_state=7).fit(A); c = np.bincount(k.labels_, l, m) / np.maximum(np.bincount(k.labels_, minlength=m), 1); ada = np.bincount(k.labels_, minlength=m) > 0; t = f"{KNeighborsRegressor(5).fit(k.cluster_centers_[ada], c[ada]).score(B, u):14.3f}"
    else: t = f"{'-':>14}"
    print(f"{m:14d} {np.mean(h):8.3f} {t}")

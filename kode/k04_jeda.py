"""Kebocoran di batas lipatan dan perbaikannya dengan jeda."""
import numpy as np
import polars as pl
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_udara import DATA

H = 72                                        # sasaran: rata-rata PM2.5 selama H jam ke depan
d = (pl.read_parquet(DATA / "udara_bersih.parquet").filter(pl.col("station") == "Dongsi").sort("waktu")
     .with_columns(y=pl.col("PM2.5").reverse().rolling_mean(H, min_samples=48).reverse().shift(-1),
                   r=pl.col("PM2.5").rolling_mean(24, min_samples=12), s=pl.col("TEMP").rolling_mean(24), t=pl.col("PRES").rolling_mean(24),
                   u=pl.col("DEWP").rolling_mean(24)).drop_nulls(["y", "r", "s", "t", "u"]))
X, y = d.select("r", "s", "t", "u").to_numpy(), d["y"].to_numpy()
def galat(blok, jeda):
    h = []
    for a in range(0, len(y), blok * 5):
        for k in range(5):
            u = np.arange(a + k * blok, min(a + (k + 1) * blok, len(y)))
            if len(u) < 24: continue
            l = np.ones(len(y), bool); l[max(u[0] - jeda, 0):u[-1] + 1 + jeda] = False
            h.append(np.abs(M().fit(X[l], y[l]).predict(X[u]) - y[u]).mean() * len(u))
    return sum(h) / len(y)
M = lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(10, weights="distance"))
print(f"jam {len(y)}, sasaran merangkum {H} jam\npanjang blok uji    tanpa jeda   jeda 72 jam   jeda 144 jam")
for blok in (168, 720, 2160):
    print(f"{blok // 24:4d} hari {galat(blok, 0):20.1f} {galat(blok, 72):13.1f} {galat(blok, 144):14.1f}")

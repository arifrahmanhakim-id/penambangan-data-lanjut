"""Membandingkan perkiraan galat dari tiga cara membagi data berurutan dengan galat sesungguhnya."""
import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold, TimeSeriesSplit
from data_udara import DATA

d = (pl.read_parquet(DATA / "udara_bersih.parquet").filter(pl.col("station") == "Dongsi").sort("waktu")
     .with_columns(jam=pl.col("waktu").dt.hour(), hari=pl.col("waktu").dt.ordinal_day(),
                   nomor=pl.int_range(pl.len())).drop_nulls("PM2.5"))
X = d.select("TEMP", "PRES", "DEWP", "RAIN", "WSPM", "jam", "hari", "nomor").to_numpy()
y = d["PM2.5"].to_numpy()
depan = (d["waktu"] >= pl.select(pl.datetime(2016, 3, 1)).item()).to_numpy()
A, b = X[~depan], y[~depan]
def galat(P, q, U, v):
    m = LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=7, n_jobs=4, verbose=-1)
    return np.abs(m.fit(P, q).predict(U) - v).mean()
print("cara memperkirakan galat          galat mutlak rata-rata")
for nama, cara in (("lipatan acak", KFold(5, shuffle=True, random_state=7)), ("lipatan berupa blok waktu", KFold(5)),
                   ("latih masa lalu, uji berikutnya", TimeSeriesSplit(5))):
    g = np.mean([galat(A[i], b[i], A[j], b[j]) for i, j in cara.split(A)])
    print(f"{nama:<34} {g:8.1f}")
g = galat(A, b, X[depan], y[depan])
print(f"{'kenyataan pada tahun berikutnya':<34} {g:8.1f}")

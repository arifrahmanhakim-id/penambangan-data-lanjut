"""Perataan yang mengintip masa depan pada peramalan PM2.5 enam jam ke depan."""
import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from data_udara import muat

d = muat().filter(pl.col("station") == "Dongsi").with_columns(pl.col("PM2.5").forward_fill()).drop_nulls("PM2.5")
p = pl.col("PM2.5")
d = d.with_columns(
    sasaran=p.shift(-6), kini=p, lalu3=p.shift(3), lalu24=p.shift(24), jam=pl.col("waktu").dt.hour(),
    rata_mundur=p.rolling_mean(13), rata_tengah=p.rolling_mean(13, center=True)).drop_nulls(
    ["sasaran", "lalu24", "rata_mundur", "rata_tengah"])
batas = pl.datetime(2016, 3, 1)
dasar = ["kini", "lalu3", "lalu24", "jam", "TEMP", "PRES", "DEWP", "WSPM"]
print(f"latih {d.filter(pl.col('waktu') < batas).height}, uji {d.filter(pl.col('waktu') >= batas).height}")
y = d.filter(pl.col("waktu") >= batas)["sasaran"].to_numpy()
kini = d.filter(pl.col("waktu") >= batas)["kini"].to_numpy()
print("fitur                              galat mutlak rata-rata")
print(f"{'nilai sekarang diulang':<34} {np.abs(y - kini).mean():8.1f}")
for nama, tambah in (("rata-rata 13 jam ke belakang", "rata_mundur"), ("rata-rata 13 jam di tengah", "rata_tengah")):
    X = d.select(dasar + [tambah]).to_pandas()
    a = (d["waktu"] < pl.select(batas).item()).to_numpy()
    m = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, random_state=7, n_jobs=2, verbose=-1)
    t = m.fit(X[a], d["sasaran"].to_numpy()[a]).predict(X[~a])
    print(f"{nama:<34} {np.abs(y - t).mean():8.1f}")

"""Menyandikan jam sebagai angka, siklus, dan kategori, serta menambah nilai masa lalu."""
import numpy as np
import polars as pl
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_udara import DATA

d = (pl.read_parquet(DATA / "udara_bersih.parquet").filter(pl.col("station") == "Dongsi")
     .with_columns(pl.col("O3", "TEMP", "DEWP", "PRES", "WSPM").forward_fill()))
jam = pl.col("waktu").dt.hour()
bulan = pl.col("waktu").dt.ordinal_day()
o = pl.col("O3")
d = d.with_columns(
    jam=jam, hari=bulan,
    sin1=(2 * np.pi * jam / 24).sin(), cos1=(2 * np.pi * jam / 24).cos(),
    sin2=(4 * np.pi * jam / 24).sin(), cos2=(4 * np.pi * jam / 24).cos(),
    sinh=(2 * np.pi * bulan / 365.25).sin(), cosh=(2 * np.pi * bulan / 365.25).cos(),
    lalu24=o.shift(24), lalu48=o.shift(48), rata7=o.shift(24).rolling_mean(168),
    **{f"j{k}": (jam == k).cast(pl.Float64) for k in range(24)}).drop_nulls(["O3", "rata7"])
latih = (d["waktu"] < pl.select(pl.datetime(2016, 3, 1)).item()).to_numpy()
y = d["O3"].to_numpy()
cuaca = ["TEMP", "DEWP", "PRES", "WSPM"]
siklus = ["sin1", "cos1", "sin2", "cos2", "sinh", "cosh"]
F = {"jam dan hari sebagai angka": ["jam", "hari"], "siklus sinus dan kosinus": siklus,
     "24 kolom jam + siklus tahunan": [f"j{k}" for k in range(24)] + ["sinh", "cosh"],
     "siklus + cuaca": siklus + cuaca,
     "siklus + cuaca + masa lalu": siklus + cuaca + ["lalu24", "lalu48", "rata7"]}
print(f"latih {latih.sum()}, uji {(~latih).sum()}")
print("fitur regresi linear               kolom   galat   R2")
for nama, k in F.items():
    X = d.select(k).to_numpy()
    m = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 11))).fit(X[latih], y[latih])
    t = m.predict(X[~latih]); u = y[~latih]
    print(f"{nama:<34} {len(k):5d} {np.abs(u - t).mean():7.1f} {1 - ((u - t) ** 2).sum() / ((u - u.mean()) ** 2).sum():6.3f}")

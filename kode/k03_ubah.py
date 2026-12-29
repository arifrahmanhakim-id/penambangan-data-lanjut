"""Mengubah bentuk sebaran dan sasaran, lalu menambah interaksi, pada model linear dan pohon"""
import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from scipy.stats import boxcox, skew
from sklearn.linear_model import LinearRegression
from data_udara import DATA

d = pl.read_parquet(DATA / "udara_bersih.parquet").filter(pl.col("station") == "Aotizhongxin").sort("waktu")
kolom = ["TEMP", "PRES", "DEWP", "WSPM"]
d = d.with_columns(pl.col("CO").shift(24).alias("lalu"), esok=pl.col("PM2.5"), pm=pl.col("PM2.5").shift(24)).drop_nulls(["lalu", "esok", "pm", *kolom])
y = d["esok"].to_numpy(); w = d["waktu"].to_numpy(); L = w < np.datetime64("2016-03-01")
print(f"baris latih {L.sum()}, uji {(~L).sum()}")
print("kemencengan PM2.5", f"{skew(y[L]):.2f}", " setelah akar", f"{skew(np.sqrt(y[L])):.2f}", " setelah log", f"{skew(np.log(y[L])):.2f}")
z, lam = boxcox(y[L]); print(f"Box-Cox memilih lambda {lam:.2f}, kemencengan {skew(z):.2f}")

X = d.select("pm", "lalu", *kolom).to_numpy()
def ukur(p): return np.abs(p - y[~L]).mean(), np.sqrt(np.mean((p - y[~L]) ** 2)), p.mean() / y[~L].mean()
def cetak(nama, p): print(f"{nama:38s} {ukur(p)[0]:7.1f} {ukur(p)[1]:7.1f} {ukur(p)[2]:12.2f}")
XL = X.copy(); XL[:, :2] = np.log(XL[:, :2])
print("\nregresi linear                            MAE    RMSE   rata/nyata")
m = LinearRegression().fit(X[L], y[L]); cetak("apa adanya", m.predict(X[~L]))
m = LinearRegression().fit(XL[L], y[L]); cetak("fitur dilogkan", m.predict(XL[~L]))
m = LinearRegression().fit(XL[L], np.log(y[L])); p = np.exp(m.predict(XL[~L])); cetak("fitur dan sasaran dilogkan", p)
sisa = np.log(y[L]) - m.predict(XL[L]); cetak("ditambah koreksi rata-rata sisa", p * np.exp(sisa).mean())
def silang(A):
    B = (A - XL[L].mean(0)) / XL[L].std(0); i, j = np.triu_indices(B.shape[1])
    return np.column_stack([B, B[:, i] * B[:, j]])
m = LinearRegression().fit(silang(XL[L]), np.log(y[L])); s = np.exp(np.log(y[L]) - m.predict(silang(XL[L]))).mean()
cetak("ditambah interaksi dan kuadrat", np.exp(m.predict(silang(XL[~L]))) * s)
print("\nboosting                                  MAE    RMSE   rata/nyata")
atur = dict(n_estimators=200, learning_rate=0.05, min_child_samples=50, random_state=7, n_jobs=2, verbose=-1)
cetak("apa adanya", LGBMRegressor(**atur).fit(X[L], y[L]).predict(X[~L]))
cetak("fitur dilogkan", LGBMRegressor(**atur).fit(XL[L], y[L]).predict(XL[~L]))
cetak("sasaran dilogkan", np.exp(LGBMRegressor(**atur).fit(X[L], np.log(y[L])).predict(X[~L])))
cetak("galat mutlak sebagai kerugian", LGBMRegressor(objective="l1", **atur).fit(X[L], y[L]).predict(X[~L]))

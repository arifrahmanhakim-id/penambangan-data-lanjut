"""Memisahkan deret menjadi tren, musiman, dan sisa, lalu mengukur kekuatannya."""
import numpy as np
import polars as pl
from statsmodels.tsa.seasonal import MSTL
from data_udara import DATA

d = (pl.read_parquet(DATA / "udara_bersih.parquet").filter(pl.col("station") == "Dongsi").sort("waktu")
     .filter(pl.col("waktu").is_between(pl.datetime(2015, 3, 1), pl.datetime(2016, 2, 29, 23))))
print("deret      ragam sisa   kekuatan tren   musiman harian   musiman mingguan")
for k in ("TEMP", "O3", "PM2.5", "NO2"):
    y = d[k].interpolate().forward_fill().backward_fill().to_numpy()
    h = MSTL(y, periods=(24, 168)).fit()
    r, t, s = h.resid, h.trend, h.seasonal
    kuat = lambda bagian: max(0, 1 - r.var() / (bagian + r).var())
    print(f"{k:<10} {r.var() / y.var():10.3f} {kuat(t):15.3f} " f"{kuat(s[:, 0]):16.3f} {kuat(s[:, 1]):18.3f}")
def acf(y, k):
    y = y - y.mean(); return (y[k:] * y[:-k]).sum() / (y * y).sum()
print("\nautokorelasi pada jarak (jam)      1      6     24     48    168")
for k in ("O3", "PM2.5"):
    y = d[k].interpolate().forward_fill().backward_fill().to_numpy()
    print(f"{k:<28}", " ".join(f"{acf(y, j):6.2f}" for j in (1, 6, 24, 48, 168)))

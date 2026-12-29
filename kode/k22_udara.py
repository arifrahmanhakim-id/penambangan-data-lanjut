"""Sensor maya PM2,5: kapan model perlu dilatih ulang selama tiga tahun?"""
import time
import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from data_udara import DATA

d = pl.read_parquet(DATA / "udara_bersih.parquet").drop_nulls(["PM2.5", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "WSPM"])
d = d.filter(pl.col("station").is_in(["Dongsi", "Shunyi", "Changping", "Wanliu"])).sort("waktu")
FITUR = ["SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "WSPM"]
b = (d["waktu"].dt.year() * 12 + d["waktu"].dt.month()).to_numpy(); bulan = np.unique(b)
X, y = d.select(FITUR).to_numpy(), d["PM2.5"].to_numpy()
def latih(m): return LGBMRegressor(n_estimators=150, learning_rate=0.08, num_leaves=31, objective="l1", random_state=7, n_jobs=4, verbose=-1).fit(X[m], y[m])
def psi(a, c, k=10):
    """Population stability index antara data latih dan data sebulan."""
    t = np.quantile(a, np.linspace(0, 1, k + 1)[1:-1]); f = lambda v: np.bincount(np.searchsorted(t, v), minlength=k) / len(v) + 1e-4
    p, q = f(a), f(c); return ((q - p) * np.log(q / p)).sum()
awal = bulan[:12]; dasar = np.isin(b, awal); uji = bulan[12:]
m0 = latih(dasar); galat = lambda m, k: np.abs(m.predict(X[b == k]) - y[b == k]).mean() / np.abs(y[b == k] - np.median(y[b == k])).mean()
E_, jumlah, detik = {}, {}, {}
def jalan(nama, kapan, jendela=12):
    """kapan(k, riwayat galat): apakah model dilatih ulang setelah bulan k selesai."""
    m, r, n, t = m0, [], 0, time.perf_counter()
    for k in uji:
        r.append(galat(m, k))
        if kapan(k, r): m = latih((b > k - jendela) & (b <= k)); n += 1; r.append(None)
    E_[nama] = [x for x in r if x is not None]; jumlah[nama] = n; detik[nama] = time.perf_counter() - t
def terakhir(r): return r[len(r) - r[::-1].index(None):] if None in r else r
jalan("tidak pernah", lambda k, r: False)
jalan("setiap bulan", lambda k, r: True)
jalan("setiap enam bulan", lambda k, r: (k - uji[0]) % 6 == 5)
jalan("bila galat naik 15%", lambda k, r: len(terakhir(r)) >= 2 and terakhir(r)[-1] > 1.15 * np.mean(terakhir(r)[:-1]))
P = np.array([[psi(X[dasar, j], X[b == k, j]) for j in range(len(FITUR))] for k in uji]).max(1)
jalan("bila PSI terbesar > 0,25", lambda k, r: P[k - uji[0]] > 0.25)
if __name__ == "__main__":
    print(f"baris {len(y)}, bulan latih {len(awal)}, bulan uji {len(uji)}\n")
    print("melatih ulang                 berapa kali   galat nisbi   tahun ke-1   ke-2   ke-3")
    for n, e in E_.items(): print(f"{n:<29} {jumlah[n]:11d} {np.mean(e):13.3f} {np.mean(e[:12]):12.3f} {np.mean(e[12:24]):6.3f} {np.mean(e[24:]):6.3f}")
    print(f"\nbulan dengan PSI > 0,25: {(P > 0.25).sum()} dari {len(P)}, korelasi PSI dengan galat model awal {np.corrcoef(P, E_['tidak pernah'])[0, 1]:.2f}")
    print("bulan (tahun ke-1) " + " ".join(f"{(k - 1) % 12 + 1:4d}" for k in uji[:12]))
    print("PSI terbesar       " + " ".join(f"{v:4.2f}" for v in P[:12]))
    print("galat nisbi        " + " ".join(f"{v:4.2f}" for v in E_["tidak pernah"][:12]))

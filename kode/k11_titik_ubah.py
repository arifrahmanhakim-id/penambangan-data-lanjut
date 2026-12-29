"""Mencari saat sebuah deret berubah tingkat, dengan pemrograman dinamis dan denda"""
import numpy as np
import polars as pl
from data_ritel import muat
from data_udara import DATA

def potong(x, denda, pendek=2):
    """Pembagian dengan jumlah kuadrat sisa ditambah denda yang terkecil."""
    n = len(x); s, q = np.r_[0, np.cumsum(x)], np.r_[0, np.cumsum(x ** 2)]
    F = np.r_[-denda, np.full(n, np.inf)]; asal = np.zeros(n + 1, int)
    for t in range(pendek, n + 1):
        u = np.arange(0, t - pendek + 1)
        biaya = F[u] + q[t] - q[u] - (s[t] - s[u]) ** 2 / (t - u) + denda
        asal[t] = u[np.argmin(biaya)]; F[t] = biaya.min()
    titik, t = [], n
    while t > 0: t = asal[t]; titik.append(int(t))
    return sorted(titik)[1:]

def ragam(x):
    """Ragam derau dari selisih berurutan, tahan terhadap perubahan tingkat."""
    e = np.diff(x); return (1.4826 * np.median(np.abs(e - np.median(e)))) ** 2 / 2

print("contoh kecil", potong(np.array([2, 3, 2, 3, 8, 9, 8, 9.]), 4))
a = np.random.default_rng(7); n = 300; benar = [100, 180]
print("\nderet buatan 300 titik, perubahan pada 100 dan 180, 300 ulangan")
print("tinggi loncatan   denda   titik ditemukan   dua-duanya dalam 5 langkah   titik palsu")
for lompat in (0.5, 1.0, 2.0):
    dasar = np.zeros(n); dasar[100:180] = lompat
    for nama, f in (("2 log n", 2), ("3 log n", 3)):
        H = []
        for _ in range(300):
            t = potong(dasar + a.normal(size=n), f * np.log(n)); kena = [any(abs(u - b) <= 5 for u in t) for b in benar]
            H.append((len(t), all(kena), sum(all(abs(u - b) > 5 for b in benar) for u in t)))
        H = np.mean(H, 0); print(f"{lompat:15.1f} {nama:>8s} {H[0]:16.2f} {H[1]:28.3f} {H[2]:14.2f}")
print("\nderet tanpa perubahan apa pun, bagian yang diberi titik ubah")
for rho in (0, .3, .6):
    H = []
    for _ in range(300):
        e = a.normal(size=n)
        for t in range(1, n): e[t] = rho * e[t - 1] + np.sqrt(1 - rho ** 2) * e[t]
        H.append((len(potong(e, 3 * np.log(n))) > 0, len(potong(e, 3 * np.log(n) * (1 + rho) / (1 - rho))) > 0))
    print(f"kaitan antarwaktu {rho:.1f}   denda biasa {np.mean(H, 0)[0]:.3f}   denda disesuaikan {np.mean(H, 0)[1]:.3f}")

m = muat().group_by_dynamic("waktu", every="1w").agg(pl.col("pembeli").n_unique().alias("p")); m = m[1:-1]; x = np.log(m["p"].to_numpy())
print(f"\npembeli per minggu toko daring, {len(x)} minggu, simpangan derau {ragam(x) ** .5:.3f}")
for f in (3, 6):
    t = potong(x, f * np.log(len(x)) * ragam(x)); b = [0, *t, len(x)]
    print(f"denda {f} log n:", "; ".join(f"{m['waktu'][u]:%d-%m-%Y} {np.exp(x[u:v].mean()):.0f}" for u, v in zip(b, b[1:])))
d = pl.read_parquet(DATA / "udara_bersih.parquet").sort("waktu").group_by_dynamic("waktu", every="1mo").agg(pl.col("SO2").mean()); y = np.log(d["SO2"].to_numpy()); z = y - np.array([y[i % 12::12].mean() for i in range(len(y))])
t = potong(z, 3 * np.log(len(z)) * ragam(z)); b = [0, *t, len(z)]; print("\nSO2 bulanan setelah pola musim dibuang:", "; ".join(f"{d['waktu'][u]:%m-%Y} {np.exp(z[u:v].mean()):.2f}" for u, v in zip(b, b[1:])))

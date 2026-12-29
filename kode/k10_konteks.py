"""Anomali yang hanya ganjil menurut keadaannya: menurut musim, menurut jam, dan menurut tetangga"""
import numpy as np
import polars as pl
from data_udara import DATA

d = pl.read_parquet(DATA / "udara_bersih.parquet").pivot("station", index="waktu", values="TEMP").sort("waktu").drop_nulls()
w = d["waktu"]; T = d.drop("waktu").to_numpy(); nama = d.columns[1:]; a = np.random.default_rng(7)
bulan, jam = w.dt.month().to_numpy() - 1, w.dt.hour().to_numpy(); L = w.dt.year().to_numpy() < 2016
print(f"jam {len(T)}, stasiun {T.shape[1]}, suhu {T.min():.1f} sampai {T.max():.1f} derajat")
uji = np.flatnonzero(~L); n = len(uji); S = T[uji].copy(); salah = np.zeros(S.shape, bool)
i, j = a.choice(n, 300, replace=False), a.integers(T.shape[1], size=300)        # 300 catatan dibuat ganjil
jauh = np.array([a.choice(np.flatnonzero((bulan == (bulan[uji[x]] + 6) % 12) & (jam == jam[uji[x]]) & L)) for x in i])
beda = np.abs(T[jauh, j] - S[i, j]); S[i, j] = T[jauh, j]; salah[i, j] = True
print(f"300 catatan ditukar dengan suhu enam bulan sebelumnya, pergeseran tengah {np.median(beda):.1f} derajat")

def baku(kelompok, m):
    """Skor z tahan pencilan di dalam setiap kelompok."""
    Z = np.zeros(S.shape)
    for g in range(m):
        A = T[L][kelompok[L] == g]; med = np.median(A, 0)
        mad = 1.4826 * np.median(np.abs(A - med), 0)
        p = kelompok[uji] == g; Z[p] = np.abs(S[p] - med) / mad
    return Z
satu = np.zeros(len(T), int); skor = {"seluruh catatan": baku(satu, 1), "menurut bulan": baku(bulan, 12), "menurut bulan dan jam": baku(bulan * 24 + jam, 288)}
med = lambda M: np.median(M, 1, keepdims=True)
R = T[L] - med(T[L]); c = np.median(R, 0); s = 1.4826 * np.median(np.abs(R - c), 0); skor["terhadap stasiun lain"] = np.abs(S - med(S) - c) / s
lalu = np.vstack([S[:1], S[:-1]]); D = np.diff(T[L], axis=0); g = 1.4826 * np.median(np.abs(D - np.median(D, 0)), 0); skor["terhadap jam sebelumnya"] = np.abs(S - lalu) / g
def ringkas(nama, Z, baris=slice(None)):
    u = np.argsort(-Z.ravel())[:300]; b = salah.ravel()[u].mean(); t = np.quantile(Z[~salah], .999); return f"{nama:26s} {b:15.3f} {(Z[salah] > t).mean():26.3f}"
print("\npembanding                 300 teratas benar   tertangkap pada 1 alarm palsu per 1.000")
for x, Z in skor.items(): print(ringkas(x, Z))
pangkat = lambda Z: np.argsort(np.argsort(Z.ravel())).reshape(Z.shape) / Z.size
gab = lambda *k: -sum(np.log(1 - pangkat(skor[x]) + 1e-9) for x in k)
print(ringkas("bulan-jam dan stasiun lain", gab("menurut bulan dan jam", "terhadap stasiun lain")))
Z = skor["terhadap stasiun lain"]; t = np.quantile(Z[~salah], .999); print("\nbesar pergeseran   banyak   tertangkap oleh pembanding stasiun lain")
b = np.abs(S - T[uji])[salah]; tangkap = (Z > t)[salah]
for x, y in ((0, 5), (5, 15), (15, 25), (25, 50)): p = (b >= x) & (b < y); print(f"{x:3d} sampai {y:3d} {p.sum():12d} {tangkap[p].mean():14.3f}")
kota = S.copy(); kota[2000:2024] += 12; geser = np.abs(kota - med(kota) - c) / s; S = kota
print("\nseluruh kota naik 12 derajat selama 24 jam, bagian yang diberi tanda")
print(f"terhadap stasiun lain {(geser[2000:2024] > t).mean():.3f}, menurut bulan dan jam {(baku(bulan * 24 + jam, 288)[2000:2024] > np.quantile(skor['menurut bulan dan jam'][~salah], .999)).mean():.3f}")

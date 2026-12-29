"""Meringkas dua belas stasiun menjadi beberapa komponen utama."""
import numpy as np
import polars as pl
from data_udara import DATA

print("contoh kecil", np.linalg.eigvalsh(np.array([[1, 0.8], [0.8, 1]]))[::-1].round(2))
d = pl.read_parquet(DATA / "udara_bersih.parquet").pivot("station", index="waktu", values="PM2.5").drop_nulls().sort("waktu")
nama = d.columns[1:]
A = np.log(d.select(nama).to_numpy())
batas = int(0.75 * len(A))
mu, sd = A[:batas].mean(0), A[:batas].std(0)
L, U = (A[:batas] - mu) / sd, (A[batas:] - mu) / sd
nilai, vektor = np.linalg.eigh(np.cov(L.T))
nilai, vektor = nilai[::-1], vektor[:, ::-1] * np.sign(vektor[:, ::-1].sum(0))
print(f"jam lengkap di 12 stasiun {len(A)}, korelasi rata-rata {(np.corrcoef(L.T).sum() - 12) / 132:.3f}")
print("bagian keragaman", (nilai / nilai.sum()).round(3)[:5])
print("kumulatif       ", (nilai.cumsum() / nilai.sum()).round(3)[:5])
print("\nkomponen  keragaman data uji yang terjelaskan")
for k in (1, 2, 3, 5):
    V = vektor[:, :k]
    print(f"{k:5d} {1 - ((U - U @ V @ V.T) ** 2).sum() / ((U - U.mean(0)) ** 2).sum():18.3f}")
print("\nbobot komponen 1 dan 2")
for i in np.argsort(-vektor[:, 1]):
    print(f"{nama[i]:<14} {vektor[i, 0]:6.2f} {vektor[i, 1]:6.2f}")

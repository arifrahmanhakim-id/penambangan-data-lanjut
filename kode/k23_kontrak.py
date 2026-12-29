"""Kontrak data: aturan tertulis yang memeriksa kiriman sebelum model dipanggil."""
import numpy as np
import pandas as pd
from k23_latih import data

*_, U, yu, _ = data(); A, *_ = data(); a = np.random.default_rng(7)
ATURAN = {
    "nilai masuk 80 sampai 200": lambda d: d["nilai_masuk"].between(80, 200),
    "lulus tidak melebihi yang diambil": lambda d: (d["lulus_1"] <= d["ambil_1"]) & (d["lulus_2"] <= d["ambil_2"]),
    "ada nilai bila ada yang lulus": lambda d: (d["lulus_2"] == 0) | (d["nilai_2"] > 0),
    "tidak lulus satu pun setelah semester 1 lancar": lambda d: ~((d["lulus_1"] >= 5) & (d["lulus_2"] == 0)),
}
def rata(d, acuan):
    """Aturan untuk seluruh kiriman: rata-rata tidak bergeser lebih dari empat galat baku."""
    z = (d.mean() - acuan.mean()).abs() / (acuan.std() / np.sqrt(len(d)))
    return z.idxmax(), z.max()
def rusak(X, jenis):
    X = X.copy(); i = a.random(len(X)) < 0.3
    if jenis == "skala nilai masuk berubah": X["nilai_masuk"] /= 10
    if jenis == "semester 2 terisi nol": X.loc[i, ["nilai_2", "lulus_2"]] = 0
    if jenis == "status biaya terbalik": X["biaya_lunas"] = 1 - X["biaya_lunas"]
    if jenis == "kolom semester tertukar": X[["lulus_1", "lulus_2"]] = X[["lulus_2", "lulus_1"]].to_numpy()
    return X
dasar = pd.Series({n: (~f(A)).mean() for n, f in ATURAN.items()})
print("bagian baris yang melanggar pada data latih"); [print(f"  {n:<48} {v:.3f}") for n, v in dasar.items()]
print("\nkiriman                   baris melanggar  pergeseran terbesar")
for j in ("normal", "skala nilai masuk berubah", "semester 2 terisi nol", "status biaya terbalik", "kolom semester tertukar"):
    X = rusak(U, j); L = pd.DataFrame({n: ~f(X) for n, f in ATURAN.items()}); k, z = rata(X, A)
    print(f"{j:<25} {L.any(axis=1).mean():15.3f}  {k} ({z:.1f})")
